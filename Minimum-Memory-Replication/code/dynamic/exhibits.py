"""Build dynamic tables and figures from the archived analysis. Run at project root."""
import pandas as pd
import numpy as np
from tree import ROOT,GRID
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def df(name):return pd.read_csv(ROOT/(name+'.csv'),dtype={'arm':str,'path':str})
def save(name,rows):
    Path('paper/tables/'+name+'.tex').write_text(''.join(' & '.join(map(str,row))+r'\\'+'\n' for row in rows))
names={'distil':'DistilGPT2','neo':'GPT-Neo','smol':'SmolLM','qbase':'Qwen2.5'}
p=df('paths')
d=df('bymodel').set_index(['model','mode','arm'])
for g in ['chain','walk']:
    assert len(p[p['mode']==g])==192*18
def compare():
    out=[]
    for m in ('chain','walk'):
        for k,label in names.items():
            x=d.loc[(k,m)]
            out.append([label,m.capitalize()]+[f'{x.loc[a,"mae"]:.5f}' for a in
                ['66666','88844','44488','calbest','adaptive','oracle']])
    save('dmodels',out)
    d1=df('pooled').set_index('arm')
    def table():
        for key,desc in [('FFFFF','FP32'),('44444','44444'),('66666','66666'),('88888','88888'),
                         ('88844','88844'),('44488','44488'),('calbest','Fixed by calibration'),
                         ('adaptive','Adaptive'),('oracle','Hindsight')]:
            z=d1.loc[key]
            yield [desc, f'{z.mae:.5f}',f'{100*z.agree:.2f}',int(z.exact),
                (p[p.arm==key].largest<=.05).sum(),f'{100*z.correct:.2f}',int(z.solved)]
    save('dresults',table())
    u=df('bymode').set_index(['mode','arm'])
    save('dlast',[[m.capitalize(),a,f'{u.loc[(m,"FFFF"+a),"final"]:.5f}',f'{u.loc[(m,a*5),"final"]:.5f}',
        int(u.loc[(m,'FFFF'+a),'exact']),int(u.loc[(m,a*5),'exact'])]for m in ['chain','walk']for a in '468'])
    z=df('nested').query('eps==0.05').groupby(['mode','model']).sum(numeric_only=True)
    save('dnested',[[name]+[int(z.loc[(m,k),a]) for m in ['chain','walk']for a in ['hold','minimum','b4']]
                    for k,name in names.items()])
    # Extend results with paired diagnostics. Each row always has the same input across arms.
    q=p.pivot(index=['model','mode','layout','row'],columns='arm',values='mae')
    results=[]
    for a,b in [('adaptive','66666'),('adaptive','calbest'),('88844','44488'),('88844','66666')]:
        for key in ['all',*names]:
            e=q if key=='all' else q.drop(key)
            z=e[a]-e[b]
            rec=dict(arm=a,base=b,excluded=key,arm_mae=e[a].mean(),base_mae=e[b].mean(),
                     relative_gain=1-e[a].mean()/e[b].mean())
            for label,v in [('row',z),('layout',z.groupby(level=[0,1,2]).mean()),
                            ('cell',z.groupby(level=[0,1]).mean())]:
                for sign,op in [('win',v<0),('tie',v==0),('loss',v>0)]:rec[label+'_'+sign]=op.sum()
            results.append(rec)
    pd.DataFrame(results).to_csv(ROOT/'sensitivity.csv',index=False)
    p.groupby(['mode','arm','first']).size().unstack(fill_value=0).to_csv(ROOT/'first.csv')
def figures():
    plt.rcParams.update({'font.family':['IBM Plex Sans','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,
        'text.color':'#173248','axes.labelcolor':'#173248','axes.spines.right':False,'axes.spines.top':False,
        'axes.spines.left':False,'axes.edgecolor':'#D2DFE2','xtick.color':'#476070','ytick.color':'#476070'})
    ink='#16364D';teal='#00796F';clay='#BF5526';blue='#356CA7'
    data=df('curves')
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.99),sharey=True)
    fig.subplots_adjust(left=.085,right=.978,top=.78,bottom=.16,wspace=.13)
    for i,mode in enumerate(['chain','walk']):
        ax=axes[i]; ax.grid(axis='y',color='#E2EAEE',lw=.8)
        for lab,c,m in [('88844',teal,'o'),('66666',ink,'s'),('44488',clay,'^')]:
            t=data[(data['mode']==mode)&(data.arm==lab)].sort_values('step')
            ax.plot(t.step+1,t.mae,c=c,lw=2,marker=m,ms=5,label=lab)
        ax.set_xticks(range(1,6));ax.set_ylim(0,.18);ax.set_yticks(np.arange(0,.181,.03))
        ax.tick_params(length=0,pad=4)
        ax.set_xlabel('Cache write');ax.set_title(['A    Fixed chain','B    Answer-dependent walk'][i],loc='left',fontsize=10,fontweight='bold')
        if i==0:ax.set_ylabel('Mean absolute probability error')
        ax.axvline(3.5,color='#91A8B4',ls='--',lw=1)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.52,1.02))
    fig.savefig('paper/figures/dtimeline.pdf',bbox_inches='tight',pad_inches=.03,metadata={'CreationDate':None})
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,2.7))
    s=df('pooled').set_index('arm').loc[GRID].sort_values('mae')
    labels=s.index.tolist()
    pos=np.arange(len(labels))
    colors=[teal if x=='88844' else ink if x=='66666' else clay if x=='44488' else '#9EB6C3'for x in labels]
    ax.barh(pos,s.mae,color=colors,height=.63)
    ax.set_yticks(pos,labels);ax.invert_yaxis()
    ax.set_xlim(0,.107);ax.set_xlabel('Mean absolute probability error, equal weight per trajectory')
    for j,r in enumerate(s.mae):ax.text(r+.001,j,f'{r:.4f}',va='center',fontsize=8.3)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#E2EAEE');ax.tick_params(length=0,pad=3.5)
    fig.savefig('paper/figures/dgrid.pdf',bbox_inches='tight',pad_inches=.04,metadata={'CreationDate':None});plt.close(fig)
if __name__=='__main__':compare();figures()
