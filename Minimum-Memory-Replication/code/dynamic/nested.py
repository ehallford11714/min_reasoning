"""Exploratory exact bit-time study for one fixed native rollout per input.
No external branches. The reader reproduces just the probability trace. All spaces
are public except the identity of one of 16 inputs. No transformer replay here.
"""
import csv,sys,json,itertools
from pathlib import Path
from fractions import Fraction
import pandas as pd
import numpy as np
from tree import ROOT,MODELS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graphs import _relations, _color, _clique

def partitions(prev,adj,cap):
    # Refine up to cap when possible: splitting a block never prevents its
    # later successors. The input blocks have to stay whole, though.
    if len(prev)<=cap:
        yield prev
        return
    neigh={i:{j for j in prev if any(adj[x]>>y&1 for x in i for y in j)} for i in prev}
    assert all(i not in neigh[i]for i in prev)
    pool=set(prev); color={}
    def visit(c):
        if not pool:
            yield tuple(tuple(sorted(x for i in prev if color[i]==h for x in i)) for h in range(c))
            return
        def taken(i):return {color[j] for j in neigh[i] if j in color}
        i=max(pool,key=lambda i:(len(taken(i)),len(neigh[i]&pool),i))
        ban=taken(i);pool.remove(i)
        for h in range(min(c+1,cap)):
            if h in ban or max(c,h+1)+len(pool)<cap:continue
            color[i]=h
            yield from visit(max(c,h+1))
            del color[i]
        pool.add(i)
    yield from visit(0)

def nested(prev,graphs,b,t=0):
    if t==len(b):return []
    for blocks in partitions(prev,graphs[t],2**b[t]):
        rest=nested(blocks,graphs,b,t+1)
        if rest is not None:return [blocks]+rest
    return None

def solution(a,eps):
    n,T,_=a.shape
    graphs=[_relations(a[:,j:,:].reshape(n,-1),eps)[0] for j in range(T)]
    clique=[_clique(g)for g in graphs]
    nums=[_color(g,c)[0]for g,c in zip(graphs,clique)]
    lo=[int(k-1).bit_length()for k in nums]
    assert lo==sorted(lo,reverse=True)
    # Reusing the initial color forever is feasible. A later layer cannot
    # split a previous code when no new input arrives.
    schedules=[s for s in itertools.product(*(range(x,(n-1).bit_length()+1) for x in lo))
                if all(x>=y for x,y in zip(s,s[1:]))]
    for b in sorted(schedules,key=lambda s:(sum(s),s)):
        out=nested(tuple((i,) for i in range(n)),graphs,b)
        if out is not None:break
    assert out is not None
    for j,layer in enumerate(out):
        assert len(layer)<=2**b[j]
        assert sorted(i for B in layer for i in B)==list(range(n))
        for B in layer:
            if j+1<T:assert any(set(B)<=set(C) for C in out[j+1])
            for z in a[list(B),j,:].T:
                loz,hiz=map(Fraction,(z.min(),z.max()))
                assert hiz-loz<=2*Fraction(eps)
    return dict(eps=eps,chi=nums,cliques=clique,lower=lo,bits=b,blocks=out)

def main():
    results=[]
    for k in list(MODELS)[1:]:
        if not (ROOT/k/'complete').exists():raise RuntimeError(k)
        d=pd.read_csv(ROOT/k/'branches.csv',dtype={'path':str},float_precision='round_trip')
        d=d[(d.layout>0)&d.path.str.fullmatch('F+')]
        for (mode,l),f in d.groupby(['mode','layout']):
            cols=['main','other']if mode=='chain'else['main']
            a=f.sort_values(['row','step'])[cols].to_numpy().reshape(16,5,-1)
            for e in [0.,.05]:
                results.append(dict(model=k,mode=mode,layout=int(l),**solution(a,e)))
    (ROOT/'nested.json').write_text(json.dumps(results,indent=1)+'\n')
    df=pd.DataFrame([dict(model=x['model'],mode=x['mode'],layout=x['layout'],eps=x['eps'],
        lower=sum(x['lower']),minimum=sum(x['bits']),hold=5*x['lower'][0],
        clique_cert=int(all((len(c)-1).bit_length()==a for c,a in zip(x['cliques'],x['lower']))),
        **{f'b{j}':v for j,v in enumerate(x['bits'])})for x in results])
    df.to_csv(ROOT/'nested.csv',index=False)
    print(df.groupby(['mode','eps']).sum(numeric_only=True))
if __name__=='__main__':main()
