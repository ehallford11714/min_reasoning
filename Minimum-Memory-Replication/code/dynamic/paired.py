"""Independent live-path replay comparison and exploratory signed decomposition."""
import pandas as pd
import numpy as np
from tree import ROOT, MODELS

def read(f):
    return pd.read_csv(f,dtype={'path':str},float_precision='round_trip')
def evaluate(key,a):
    ids=['mode','layout','row']
    d=read(ROOT/key/'branches.csv')
    v=read(ROOT/key/'live.csv')
    assert len(v)==480 and not v.duplicated(ids+['step']).any()
    paths=a[(a.model==key)&(a.arm=='adaptive')][ids+['path']].rename(columns={'path':'expected'})
    live=v.merge(paths,on=ids,how='left',validate='many_to_one')
    assert all(h==s[:t+1]for h,s,t in zip(live.path,live.expected,live.step))
    compare=live.merge(d,on=ids+['path','step'],validate='one_to_one',suffixes=('_run','_tree'))
    assert len(compare)==480
    for col in ['main','other','address','bytes']:
        assert compare[col+'_run'].equals(compare[col+'_tree']),col
    h=read(ROOT/key/'hybrids.csv')
    assert len(h)==864
    assert all(s=='6'*j+'F'*(5-j) for s,j in zip(h.path,h.writes))
    end=h[h.writes.isin([0,5])].merge(d,on=ids+['path'],validate='many_to_one')
    assert len(end)==288
    assert np.array_equal(np.where(end.slot==0,end.main,end.other),end.terminal)
    assert (end.addr==end.address).all()
    p=h.pivot(index=ids+['slot'],columns='writes',values='terminal')
    assert len(p)==144 and not p.isna().any().any()
    jumps=np.diff(p.to_numpy(),axis=1)
    tot=p[5]-p[0]
    assert np.max(np.abs(tot-jumps.sum(1)))<1e-14
    z=p.reset_index()[ids+['slot']].copy()
    z['model']=key;z['delta']=tot.to_numpy();z['abs_delta']=tot.abs().to_numpy()
    z['variation']=np.abs(jumps).sum(1)
    z['opposing']=(jumps.min(1)<0)&(jumps.max(1)>0)
    for j in range(5):z['jump'+str(j+1)]=jumps[:,j]
    print('PASS',key,'480 live steps, 144 terminal slots with 0 through 5 lossy writes')
    return z
def main():
    a=read(ROOT/'paths.csv')
    u=pd.concat([evaluate(k,a) for k in list(MODELS)[1:]],ignore_index=True)
    u.to_csv(ROOT/'attribution.csv',index=False)
    for col in ['jump'+str(j+1)for j in range(5)]:u[col]=u[col].abs()
    s=u.drop(columns=['layout','row','slot','model','delta']).groupby('mode').mean()
    s['cancelled_fraction']=1-s.abs_delta/s.variation
    s.to_csv(ROOT/'attribution-summary.csv')
    print(s.to_string())
if __name__=='__main__':main()
