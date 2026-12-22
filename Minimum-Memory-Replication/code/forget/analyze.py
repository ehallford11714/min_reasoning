"""Calculate exact finite-menu averages. No further model calls or training."""
import argparse,itertools,json
import numpy as np
import pandas as pd
from design import ROOT,MODELS,WEIGHTS,TASKS,sha,weight,changes,route
from pathlib import Path

def read(p):
    return pd.read_csv(p,float_precision='round_trip')
def tied(z):
    mask=z-z.min(2,keepdims=True)<=1e-12
    return mask/mask.sum(2,keepdims=True)
def select(w,z):
    return (w*z).sum(2)
def concordance(s,t):
    # Equal credit of one half to tied forecasts. Omit truly tied pairs.
    win=np.zeros(t.shape[:-1]);valid=win.copy()
    for j,k in itertools.combinations(range(4),2):
        a=s[:,:,j]-s[:,:,k];b=t[:,:,j]-t[:,:,k]
        ok=np.abs(b)>1e-12
        win+=ok*np.where(np.abs(a)<=1e-12,.5,(a*b>0).astype(float))
        valid+=ok
    return win,valid
def load_model(path,key):
    meta=json.loads((path/'config.json').read_text())
    assert not meta['mock'] and meta['files']['model.safetensors']==MODELS[key][2]
    for f,h in json.loads((path/'seal.json').read_text()).items():assert sha(path/f)==h
    x=read(path/'direct.csv').sort_values(['i','a','j'])
    z=read(path/'future.csv').sort_values(['i','a','j'])
    pred=read(path/'forecasts.csv').sort_values(['i','priority','a'])
    assert len(z)==len(x)==1280 and len(pred)==1024
    assert np.array_equal(x[['i','a','j']],z[['i','a','j']])
    return x,z,pred
def truth(task):
    vals=np.array([list(map(int,f'{i%16:04b}')) for i in range(64)])[:,None,:]
    return route(vals) if task=='walk' else vals

def evaluate(path,key):
    x,z,pred=load_model(path,key)
    b=x[x.a==-1]
    def feature(col):
        return b[[col+str(i) for i in range(4)]].to_numpy().reshape(64,4,4)
    attention=np.einsum('ija,hj->iha',feature('att'),WEIGHTS)
    shape=(64,4,4)
    def rep(a):return np.broadcast_to(a,shape)
    direct=x.p.to_numpy().reshape(64,5,4)
    table=pred.direct.to_numpy().reshape(shape)
    assert np.max(abs(table-weight(changes(direct))))<1.e-12
    out=[];diagnostics=[];fidelity=[];risks=[];points=[]
    for task in TASKS:
        v=z[task].to_numpy().reshape(64,5,4)
        ref=v[:,:1];gold=truth(task)
        binary=v>.5
        err=changes(v)
        flips=(binary[:,1:]!=binary[:,:1]).astype(float)
        correct=(binary[:,1:]==gold).astype(float)
        v0=weight((binary[:,:1]==gold).astype(float))[:,:,0]
        val=weight(err);flip=weight(flips);acc=weight(correct)
        est=(pred.walk if task=='walk' else pred.direct).to_numpy().reshape(shape)
        pr=route(direct) if task=='walk' else direct
        assert np.max(abs(est-weight(changes(pr))))<1.e-12
        penalties={'predict':est,'random':np.zeros(shape),'oldest':rep(np.arange(4)),
            'newest':rep(-np.arange(4)),'norm':rep(feature('norm')[:,0:1,:]),
            'mass':rep(feature('mass')[:,0:1,:]),'attention':attention,
            'frequency':rep(WEIGHTS),'flat':rep(est.mean(1,keepdims=True)),
            'shift':np.roll(est,-1,axis=1),'probe':table,'oracle':val}
        best=val.min(2);look=weight(err.min(axis=1,keepdims=True))[:,:,0]
        assert np.min(best-look)>-1.e-12
        hi=np.abs(est-val).max(2)
        effect=weight(abs((pr[:,1:]-pr[:,:1])-(v[:,1:]-ref)))
        assert np.max(abs(est-val)-effect)<1.e-12
        w0=tied(est)
        chosen=select(w0,val);besthat=select(w0,est)
        gap=np.diff(np.sort(est,axis=2)[:,:,:2],axis=-1)[:,:,0]
        cert=gap>2*hi+1.e-12
        assert np.max(chosen-best-2*hi)<2.e-12 and np.all(np.abs(chosen-best)[cert]<=1e-12)
        admit=besthat<=.05
        useful=(best<=.05)
        violations=admit&(chosen>.05)
        risks.append(dict(model=key,task=task,n=256,mae_all=np.mean(abs(est-val)),bias=(est-val).mean(),
            selected_est=besthat.mean(),selected_actual=chosen.mean(),mean_max_error=hi.mean(),
            confirmed=cert.sum(),can_delete=useful.sum(),approved=admit.sum(),overshoot=violations.sum(),
            false_refusal=((~admit)&useful).sum(),selective_mae=(chosen*admit).mean(),
            skip_all_cost=.05,price_policy=np.where(admit,chosen,.05).mean(),price_best=np.minimum(.05,best).mean(),
            price_value_gap=(best-look).mean(),native_accuracy=v0.mean(),adaptive_retained=1-admit.mean()*4/19))
        for a in range(4):
            for i,h in itertools.product(range(64),range(4)):
                points.append(dict(model=key,task=task,i=i,priority=h,a=a,forecast=est[i,h,a],actual=val[i,h,a],
                    error_limit=effect[i,h,a],certified=int(cert[i,h]),mae_oracle=best[i,h],
                    address_oracle=look[i,h],native_accuracy=v0[i,h]))
        for policy,s in penalties.items():
            w=tied(s);mae=select(w,val);f=select(w,flip);a=select(w,acc)
            correct_order,num=concordance(s,val)
            out.append(dict(model=key,task=task,policy=policy,mae=mae.mean(),flip=f.mean(),accuracy=a.mean(),
                regret=(mae-best).mean(),oracle_hits=select(w,val-best[:,:,None]<=1e-12).mean(),
                concordance=correct_order.sum()/num.sum(),tied_actions=((w>0).sum(2)>1).sum(),
                native=v0.mean(),oracle_revealed=look.mean()))
            for i,h in itertools.product(range(64),range(4)):
                diagnostics.append(dict(model=key,task=task,i=i,priority=h,policy=policy,
                   chosen='|'.join(map(str,np.where(w[i,h]>0)[0])),mae=mae[i,h],flip=f[i,h],
                   accuracy=a[i,h],regret=mae[i,h]-best[i,h]))
    return out,diagnostics,risks,points

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('--root',type=Path,default=ROOT);r=arg.parse_args().root
    data=[evaluate(r/k,k)for k in MODELS]
    combined={}
    for j,n in enumerate(('summary','choices','risk','forecasts-evaluated')):
        d=pd.DataFrame([row for z in data for row in z[j]])
        d.to_csv(r/(n+'.csv'),index=False);combined[n]=d
    d=combined['choices']
    paired=d.pivot(index=['model','task','i','priority'],columns='policy',values='mae')
    records=[]
    for k,g in paired.groupby(level=[0,1]):
        for b in paired.columns:
            if b=='predict':continue
            u=g.predict-g[b]
            means=u.groupby(level='i').mean()
            ly=means.groupby(means.index//16).mean()
            records.append(dict(model=k[0],task=k[1],comparison=b,
                 delta=u.mean(),better=(u<-1e-12).sum(),worse=(u>1e-12).sum(),
                 better_history=(means<-1e-12).sum(),worse_history=(means>1e-12).sum(),
                 better_layout=(ly<-1e-12).sum(),worse_layout=(ly>1e-12).sum()))
    pd.DataFrame(records).to_csv(r/'pairing.csv',index=False)
    print(combined['summary'].pivot(index=['model','task'],columns='policy',values='mae').round(5).to_string())
    print(combined['risk'].round(5).to_string(index=False))
if __name__=='__main__':main()
