"""Exploratory source-erasure test for pairs differing at one deleted bit.

The two histories in a pair have equal mass. Each question gets a free reader.
No input from an erased history can reach a merged reader except via the public
question and the remaining three bits. The cache reader may still distinguish
the histories via later contextualized vectors.
"""
import argparse
import itertools
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pandas as pd
from design import ROOT, MODELS, TASKS

def run(base,key):
    x=pd.read_csv(base/key/'direct.csv',float_precision='round_trip')
    d=pd.read_csv(base/key/'future.csv',float_precision='round_trip')
    rows=[]
    for t in ['direct',*TASKS]:
        a=x if t=='direct' else d
        v=a.sort_values(['i','a','j'])['p' if t=='direct'else t].to_numpy().reshape(64,5,4)
        for bit in range(4):
            mask=1<<(3-bit)
            for i in range(64):
                if i&mask:continue
                k=i+mask
                assert i//16==k//16
                for j in range(4):
                    y,z,r,s=map(F,(v[i,0,j],v[k,0,j],v[i,bit+1,j],v[k,bit+1,j]))
                    pre=abs(y-z);post=abs(r-s);actual=(abs(y-r)+abs(z-s))/2
                    minimum=pre/2;partial=max(pre-post,0)/2
                    signed=abs((y-z)-(r-s))/2
                    assert actual>=signed>=partial
                    candidate=y+min(max(z-y,-post),post)
                    assert abs(candidate-y)<=post and 0<=candidate<=1
                    assert abs(z-candidate)/2==partial and actual>=partial
                    rows.append(dict(model=key,task=t,block=bit+1,layout=i//16,i0=i,i1=k,start=j,
                        intact_gap=float(pre),retained_gap=float(post),merge_cost=float(minimum),
                        partial_floor=float(partial),signed_floor=float(signed),deletion_cost=float(actual),excess=float(actual-partial),
                        distinct=int(post>0),above05=int(post>F(1,20)),digit_flip=int((r>.5)!=(s>.5)),
                        below_merge=int(actual<minimum)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    base=p.parse_args().root
    a=pd.DataFrame([r for k in MODELS for r in run(base,k)])
    assert len(a)==4096
    a.to_csv(base/'merges.csv',index=False)
    f=a[a.task!='direct']
    for title,grp in [('task',['model','task','block']),('block',['model','block'])]:
        b=f.groupby(grp).agg(n=('i0','size'),intact=('intact_gap','mean'),residual=('retained_gap','mean'),
            merge=('merge_cost','mean'),partial=('partial_floor','mean'),signed=('signed_floor','mean'),realized=('deletion_cost','mean'),
            above05=('above05','sum'),distinct=('distinct','sum'),flips=('digit_flip','sum'),below=('below_merge','sum'))
        b.to_csv(base/('merges-by-'+title+'.csv'))
        if title=='block':print(b.round(5).to_string())
    print('PASS exact partial and complete merge calculations on',len(a),'source comparisons')
if __name__=='__main__':main()
