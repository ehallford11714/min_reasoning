"""Reproduce finite benchmarks, oracle tables, out-of-template transfer and budget tests."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from graphs import solve
ORDER=['pilot','gpt','instruct','base','coder']
ROOT=Path('results')
TOL=(.01,.05,.10,.20)
def bits(k): return (int(k)-1).bit_length()
def probrows(P,e):
    g=solve(P,e)
    c=np.array(g['color']); cc=g['rep']
    m=np.array([(P[c==i].max(0)+P[c==i].min(0))/2 for i in range(g['k'])])
    d=np.abs(P[:,None]-P[cc][None,:]).max(-1)
    y=np.array(cc)[d.argmin(-1)]
    assert np.abs(m[c]-P).max()<=e+1e-12
    assert np.abs(P[y]-P).max()<=e+1e-12
    assert len(set(c))==g['k']<=len(cc)==g['r']<=solve(P,e/2)['k']
    return g,y
def graphs_data(df,model,dest):
    graphs=[];transfer=[]; witnesses=[]
    ref=df.query('layout>0 and method=="native"')
    for (layout,fam),f in ref.groupby(['layout','family']):
        def mat(style): return f[f['style']==style].pivot(index='row',columns='question',values='p').to_numpy()
        A,B=mat('plain'),mat('comment')
        for e in TOL:
            pfx=dict(model=model,layout=int(layout),family=fam,eps=e)
            for label,P in [('plain',A),('comment',B),('joint',np.c_[A,B])]:
                g,y=probrows(P,e)
                ks=[solve(p[:,None],e)['k'] for p in P.T]
                z=dict(pfx,style=label,n=len(P),k=g['k'],r=g['r'],b=bits(g['k']),br=bits(g['r']),
                       known_k=max(ks),known_b=bits(max(ks)),clique=len(g['clique']))
                graphs.append(z)
                witnesses.append(dict(z,**{k:v for k,v in g.items() if k not in ['k','r']},known_ks=ks,assigned=y.tolist()))
                if label=='plain':
                    # Archive holds responses to actual cache restarts for *every* row.
                    # Choose a row using only plain queries. Evaluate its comment responses.
                    err=np.abs(B[y]-B)
                    dx=np.abs(B-A).max()
                    assert err.max()<=e+2*dx+1e-12
                    transfer.append(dict(pfx,k=g['k'],r=g['r'],b=bits(g['r']),rawbits=bits(len(P)),
                                      saved=bits(g['r'])<bits(len(P)),max_plain=np.abs(A[y]-A).max(),
                                      mae=err.mean(),maxerr=err.max(),passed=bool(err.max()<=e),
                                      delta=dx,changed=int((y!=np.arange(len(P))).sum())))
    (dest/(model+'-witnesses.json')).write_text(json.dumps(witnesses,indent=1))
    return pd.DataFrame(graphs),pd.DataFrame(transfer)

def load(m):
    d=ROOT/m
    assert (d/'complete').is_file()
    p=pd.read_csv(d/'predictions.csv',float_precision='round_trip',keep_default_na=False)
    ts=pd.read_csv(d/'timing.csv')
    assert len(ts)==270 and len(p)==23760
    cols='layout family style row question'.split()
    assert not p.duplicated(cols+['method','rate']).any()
    assert p.p.between(0,1).all()
    p['codec']=p.method+p.rate.astype(str).replace('0','')
    native=p[p.method=='native'][cols+['answer','p']].rename(columns={'p':'p0'})
    p=p.merge(native,on=cols+['answer'],validate='many_to_one')
    assert len(p)==23760
    err=p.loc[p.method=='uncut']
    maxcut=float((err.p-err.p0).abs().max())
    flips=int(((err.p>.5)!=(err.p0>.5)).sum())
    p=p[p.method!='uncut'].copy()
    assert len(p)==(144+1152)*18
    p['model']=m
    p['correct']=(p.p>.5)==p.answer
    p['agree']=(p.p>.5)==(p.p0>.5)
    p['ae']=(p.p-p.p0).abs()
    p['signed']=p.p-p.p0
    p['base_acc']=(p.p0>.5)==p.answer
    p['improve']=p.correct & ~p.base_acc
    p['harm']=~p.correct & p.base_acc
    p['split']=np.where(p.layout==0,'cal','test')
    ts['model']=m
    ts['codec']=ts.method+ts.rate.astype(str).replace('0','')
    ts['frac']=ts.bytes/ts.groupby(['layout','family']).bytes.transform('max')
    assert ts.groupby('codec').frac.nunique().max()==1
    ts['prefill_ms']=1000*ts.pre_s/ts.nrows
    ts['encode_ms']=1000*ts.pack_s/ts.nrows
    ts['restore_ms']=1000*ts.restore_s/ts.nrows
    ts['suffix_ms']=1000*ts.answer_s/(4*ts.nrows)
    ts['bundle_ms']=ts.encode_ms+ts.restore_ms+4*ts.suffix_ms
    return p,ts,dict(model=m,n=len(err),maxcut=maxcut,flips=flips)
def summarize(p,spec):
    z=p.groupby(['model']+spec+['codec'],as_index=False).agg(
      n=('p','size'),acc=('correct','mean'),native=('base_acc','mean'),agree=('agree','mean'),
      mae=('ae','mean'),maxerr=('ae','max'),improve=('improve','sum'),harm=('harm','sum'))
    z['acc_pass']=z.acc>=z.native-.01-1e-10
    z['acc_close']=(z.acc-z.native).abs()<=.01+1e-10
    z['mean_pass']=z.mae<=.05
    z['uniform_pass']=z.maxerr<=.05
    z['both']=z.mean_pass&z.acc_pass
    return z

def run(models):
    dst=ROOT/'analysis'; dst.mkdir(exist_ok=True)
    scores=[];timings=[]; sanity=[]; graphs=[]; transfers=[]
    for m in models:
        p,ts,audit=load(m)
        scores.append(p); timings.append(ts); sanity.append(audit)
        g,x=graphs_data(p,m,dst)
        graphs.append(g); transfers.append(x)
    p=pd.concat(scores); ts=pd.concat(timings)
    ts=ts[ts.layout>0]
    pm=p[p.layout>0]
    save=lambda f,n:f.to_csv(dst/(n+'.csv'),index=False)
    meta=ts.groupby(['model','codec'],as_index=False).agg(fraction=('frac','mean'),
        short_bytes=('bytes','min'),long_bytes=('bytes','max'),shared=('shared','max'),
        prefill_ms=('prefill_ms','median'),pack_ms=('encode_ms','median'),
        unpack_ms=('restore_ms','median'),suffix_ms=('suffix_ms','median'),bundle_ms=('bundle_ms','median'))
    s=summarize(p,['split']).merge(meta,on=['model','codec'])
    test=s[s.split=='test']
    save(s,'summary');save(summarize(pm,['family','style']),'by-task')
    strata=summarize(pm,['layout','family','style'])
    save(strata,'cells');save(pd.DataFrame(sanity),'restart')
    save(pd.concat(graphs),'minima'); save(pd.concat(transfers),'replay-transfer')
    def budget(a,method,col):
        return min([r for r in [8,16,32] if a.loc[method+str(r),col]]+[64])
    fc=[]; mins=[]
    for m in models:
        cal=s[(s.model==m)&(s.split=='cal')].set_index('codec')
        tst=test[test.model==m].set_index('codec')
        energy=json.loads((ROOT/m/'config.json').read_text())['pca_energy']
        assert set(energy)=={'8','16','32','64'}
        pc=min(int(k) for k,v in energy.items() if v>=.99)
        for meth in ['pca','shade','random']:
            fc.append(dict(model=m,method=meth,cal=budget(cal,meth,'mean_pass'),energy=pc,constant=16,
                        test=budget(tst,meth,'mean_pass'),test_max=budget(tst,meth,'uniform_pass')))
        for crit in ['acc_pass','acc_close','mean_pass','uniform_pass','both']:
            sel=tst[tst[crit]]
            mn=sel.fraction.min()
            mins.append(dict(model=m,criterion=crit,min_frac=mn,
                          methods=' '.join(sel[sel.fraction==mn].index)))
    save(pd.DataFrame(fc),'forecasts'); save(pd.DataFrame(mins),'budget')
    print('Restart check',sanity)
    print(test.pivot(index='codec',columns='model',values='mae').round(5).to_string())
    print(pd.DataFrame(fc).to_string(index=False))
    print(pd.DataFrame(mins).to_string(index=False))
if __name__=='__main__': run(sys.argv[1:] or ORDER)
