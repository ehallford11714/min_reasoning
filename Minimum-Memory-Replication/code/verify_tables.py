"""Independent checks on all tables. Only uses the Python standard library."""
import csv, json, itertools as it, re, math, hashlib, sys
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
from functools import lru_cache

def colorable(neighbors,k):
    # Independent exhaustive vertex assignment in fixed descending-degree order.
    if k<=0:return False
    order=sorted(range(len(neighbors)),key=lambda j:-neighbors[j].bit_count())
    def branch(i,masks):
        if i==len(order): return True
        u=order[i]; bit=1<<u
        for j,m in enumerate(masks):
            if m&neighbors[u]:continue
            if branch(i+1,masks[:j]+[m|bit]+masks[j+1:]): return True
        return len(masks)<k and branch(i+1,masks+[bit])
    return branch(0,[])

def exact(P,eps,w):
    n=len(P); e=Fraction.from_float(eps)
    z=[[Fraction.from_float(u) for u in row] for row in P]
    near=[]; far=[]
    for i,a in enumerate(z):
        D=[max(abs(u-v) for u,v in zip(a,b)) for b in z]
        near.append(sum(1<<j for j,v in enumerate(D) if v<=e))
        far.append(sum(1<<j for j,v in enumerate(D) if v>2*e))
    c=w['color']; k=w['k']; r=w['r']
    assert sorted(set(c))==list(range(k))
    assert len(c)==n and len(set(w['rep']))==r
    assert all(c[i]!=c[j] for i,j in it.combinations(range(n),2) if far[i]>>j&1)
    assert all(far[i]>>j&1 for i,j in it.combinations(w['clique'],2))
    if len(w['clique'])<k:assert not colorable(far,k-1)
    assert all(i in w['rep'] and (near[i]>>j&1) for j,i in enumerate(w['assigned']))
    assert len(w['assigned'])==n
    if r>k:
        # Exact set cover via dynamic programming, always covering lowest uncovered vertex.
        @lru_cache(None)
        def dp(left):
            if not left:return 0
            x=left&(-left)
            return 1+min(dp(left&~mask) for mask in near if x&mask)
        assert dp((1<<n)-1)==r
    assert r>=k

def check(m):
    root=Path('results');d=root/m
    with (d/'predictions.csv').open() as f: rows=list(csv.DictReader(f))
    bank=defaultdict(dict)
    for row in rows:
        q=int(row['question']); i=int(row['row']); j=int(row['layout']); s=row['style']; fam=row['family']
        assert int(row['answer']) in (0,1) and 0<=float(row['p'])<=1
        if row['method']=='native' and j:
            bank[(j,fam,s)][i,q]=float(row['p'])
    W=json.loads((root/'analysis'/(m+'-witnesses.json')).read_text())
    assert len(W)==144
    for w in W:
        j,fam,s=w['layout'],w['family'],w['style']
        styles=['plain','comment'] if s=='joint' else [s]
        P=[[bank[(j,fam,h)][i,q] for h in styles for q in range(4)] for i in range(w['n'])]
        exact(P,w['eps'],w)
    with (d/'timing.csv').open() as f: timing=list(csv.DictReader(f))
    assert len(timing)==270
    lv=dict(gpt=144,pilot=48,instruct=90,base=90,coder=48)[m]
    for v in timing:
        family,method,rate=v['family'],v['method'],int(v['rate'])
        l=int(v['length'])
        b={'native':256,'none':0,'half':128,'quant':8*rate+8,'recon':256//max(1,rate),'tail':256//max(1,rate)}.get(method,4*rate)
        extra=(2*lv*64*4*(1+rate*(2 if method=='shade' else 1))) if method in ('random','pca','shade') else 0
        assert int(v['bytes'])==2*lv*l*b and int(v['shared'])==extra
    print(m,'PASS: 144 exact joint or single-format optima and 270 cache storage records')
if __name__=='__main__':
    for m in sys.argv[1:] or ['pilot','gpt','instruct','base','coder']:check(m)
