"""Exploratory target-bit flips, competing effects and concrete example selection."""
import numpy as np
from pathlib import Path
import pandas as pd
from analyze import ORDER,ROOT,load
import sys

def contrast(m):
    p=load(m)[0].query('layout>0 and family!="repeat"')
    rows=[]; cases=[]
    for (family,layout,style,codec),t in p.groupby(['family','layout','style','codec']):
        P=t.pivot(index='row',columns='question',values='p').to_numpy()
        Y=t.pivot(index='row',columns='question',values='answer').to_numpy()
        assert P.shape==Y.shape==(16,4)
        source=((np.arange(16)[:,None]>>np.arange(3,-1,-1))&1)
        # Average effect of changing each independent input bit 0->1, all others fixed.
        for q in range(4):
            j,=np.where((source==Y[:,q,None]).all(0))[0]
            changed=np.arange(16)^2**(3-int(j))
            lo=np.where(Y[:,q]==0)[0]; hi=changed[lo]
            delta=P[hi]-P[lo]
            target=delta[:,q];others=np.delete(delta,q,axis=1)
            rows.append(dict(model=m,family=family,layout=layout,style=style,codec=codec,q=q,
                         effect=target.mean(),positive=(target>0).mean(),other_abs=np.abs(others).mean(),
                         turn=((P[hi,q]>.5)&(P[lo,q]<=.5)).mean(),
                         strongest=(target>np.abs(others).max(1)).mean()))
            if codec=='native' and family=='direct':
                for ia,ib in zip(lo,hi):
                    gap=np.abs(P[ia]-P[ib]); alt=np.delete(np.arange(4),q)
                    a=alt[np.argmin(gap[alt])]
                    cases.append(dict(model=m,layout=layout,style=style,row0=ia,row1=ib,q=q,other=a,
                                  a=P[ia,q],b=P[ib,q],c=P[ia,a],d=P[ib,a],
                                  effect=P[ib,q]-P[ia,q],dist=gap[a]))
    return pd.DataFrame(rows),pd.DataFrame(cases)
if __name__=='__main__':
    xs,cs=zip(*(contrast(m) for m in sys.argv[1:] or ORDER))
    z=pd.concat(xs); out=ROOT/'analysis'
    z.to_csv(out/'target-flips.csv',index=False)
    averages=z.groupby(['model','family','codec'],as_index=False)[['effect','positive','other_abs','turn','strongest']].mean()
    averages.to_csv(out/'target-summary.csv',index=False)
    print(averages[averages.codec=='native'].round(4).to_string(index=False))
    c=pd.concat(cs);c.to_csv(out/'cases.csv',index=False)
    print(c[c.dist<=.01].nlargest(4,'effect').to_string(index=False))
