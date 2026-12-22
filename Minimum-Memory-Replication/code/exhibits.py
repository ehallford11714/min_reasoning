"""Typeset the numerical exhibits from the archived analysis; no model needed."""
from pathlib import Path
import pandas as pd
import numpy as np
D=Path('results/analysis')
OUT=Path('paper/tables'); OUT.mkdir(exist_ok=True)
def rd(name):return pd.read_csv(D/(name+'.csv'))
def put(name,rows):
    with (OUT/(name+'.tex')).open('w') as f:
        for row in rows:
            print(row if isinstance(row,str) else ' & '.join(str(s) for s in row)+r'\\',file=f)
def pct(x):return f'{100*x:.1f}'
def prob(x):return f'{x:.4f}'
def short(x):return f'{x:.3f}'
M={'gpt':'GPT-2','instruct':'SmolLM-I','base':'SmolLM2','coder':'Qwen-Coder'}
S=rd('summary'); S=S[S.split=='test'].set_index(['model','codec'])
T=rd('by-task'); T=T[T.codec=='native']
A=rd('target-summary'); A=A[A.codec=='native'].set_index(['model','family'])
G=rd('minima'); G=G[G.model!='pilot']
F=rd('forecasts').set_index(['model','method'])
C=rd('cells'); C=C[C.model!='pilot']
Tr=rd('replay-transfer');Tr=Tr[Tr.model!='pilot']
def one(m,c):return S.loc[(m,c)]
def nat(m,f):return T[(T.model==m)&(T.family==f)].acc.mean()
def exposed(m):
    return (M[m],*[pct(nat(m,f)) for f in ('direct','repeat','alias')],pct(one(m,'native').acc),pct(one(m,'none').acc),
               *[pct(A.loc[(m,f),'strongest']) for f in ('direct','alias')])
put('performance',[exposed(m) for m in M])
def mean(k):return f'{k.mean():.2f}'
rows=[]
for f,title in [('direct','Independent'),('repeat','Repeated'),('alias','Alias')]:
    z=G[(G.family==f)&(G.eps==.05)&(G['style']=='joint')]
    rows.append([title,mean(z.known_b),mean(z.b),mean(z.br),f'{sum(z.b>z.known_b)}/16',f'{sum(z.br>z.b)}/16'])
put('counts',rows)
rows=[]
for m,title in M.items():
    a,b=one(m,'pca16'),one(m,'shade16')
    f=C[(C.model==m)&C.codec.isin(['pca16','shade16'])].pivot(index=['layout','family','style'],columns='codec',values='mae')
    rows.append([title,prob(a.mae),prob(b.mae),f'{b.mae-a.mae:+.4f}',pct(a.acc),pct(b.acc),f'{sum(f.shade16<f.pca16)}/24'])
put('rank',rows)
rows=[]
for m in M:
    a,b=F.loc[(m,'pca')],F.loc[(m,'shade')]
    rows.append([M[m],int(a.energy),int(a.cal),int(a.test),int(b.cal),int(b.test)])
put('ranksel',rows)
names={'native':'Full FP32','half':'FP16','none':'No prefix','quant4':'4-bit','quant8':'8-bit',
      'pca16':'PCA 16','random16':'Random 16','shade16':'Shade 16','tail4':'Tail 1/4','tail2':'Tail 1/2','recon4':'Recon. 1/4','recon2':'Recon. 1/2'}
for i in (8,32):
    for k,label in [('random','Random'),('pca','PCA'),('shade','Shade')]:names[k+str(i)]=label+' '+str(i)
def mini(m,crit):
    tab=S.loc[m];a=tab[tab[crit]]
    w=a.fraction.min()
    chosen=a.loc[a.fraction==w]
    return '/'.join(names[k] for k in chosen.index)
rows=[]
for m in M:
    rows.append([M[m]]+[mini(m,k) for k in ['acc_pass','mean_pass','both','uniform_pass']])
put('limits',rows)
rows=[]
for codec in ['none','random8','pca8','shade8','quant4','random16','pca16','shade16','tail4','recon4','quant8','random32','pca32','shade32','tail2','recon2','half','native']:
    z=one('gpt',codec)
    if codec in ('quant4','quant8','half','native'):rows.append(r'\midrule')
    rows.append([names[codec],f'{z.fraction*100:.3f}'.rstrip('0').rstrip('.')]+[f'{pct(one(m,codec).acc)} / {short(one(m,codec).mae)}' for m in M])
put('metrics',rows)
rows=[]
for m in M:
    a=one(m,'native')
    rows.append([M[m],int(a.short_bytes/1024),format(one(m,'quant4').short_bytes/1024,'g'),int(one(m,'shade16').short_bytes/1024),
          int(one(m,'pca16').shared/1024),int(one(m,'shade16').shared/1024)])
put('storage',rows)
rows=[]
for m in M:
    x=[one(m,i) for i in ('native','quant4','shade16','recon4')]
    rows.append([M[m],*[f'{v.suffix_ms:.2f}' for v in x],*[f'{v.pack_ms:.2f}' for v in x[1:]]])
put('times',rows)
def allstats(m):
    return S.loc[m][['acc','agree','mae','maxerr','improve','harm','fraction']]
for m in M:
    print(m)
    print(allstats(m).loc[['native','pca16','shade16','quant4','quant8','half']].round(5).to_string())
for e,z in Tr.groupby('eps'):
    print('eps',e,'n',len(z),'saved',z.saved.sum(),'rows changed',(z.changed>0).sum(),
          'still passing under comment (conditional on bits saved)',z[z.saved].passed.sum(),'max',z[z.saved].maxerr.max())
print('All 48 joint tables')
for e,z in G[G['style']=='joint'].groupby('eps'):
    print(e,'bits higher than known',sum(z.b>z.known_b),'representative symbol jump',sum(z.r>z.k),'extra bit',sum(z.br>z.b),
         'max jumping bits (known to unknown)',(z.b-z.known_b).max(),'max vs replay',(z.br-z.b).max())
print('Average MAE vs. risk at rank 16, excluding pilot')
for cc in ['pca16','shade16','quant4','quant8','half']:
    print(cc, S[(S.index.get_level_values('model')!='pilot')&(S.index.get_level_values('codec')==cc)].mae.mean())
for m in M:
    print('Strongest',m,A.loc[m].to_string())
q=rd('restart');print(q.to_string())
