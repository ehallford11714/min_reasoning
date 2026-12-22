"""Recompute tables, paired layout checks, and plots. Run at the archive root."""
import pandas as pd
import numpy as np
from pathlib import Path
from design import ROOT,MODELS,TASKS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
T=Path('paper/tables');F=Path('paper/figures')
plt.rcParams.update({'font.family':['IBM Plex Sans','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,
        'text.color':'#173248','axes.labelcolor':'#173248','axes.spines.right':False,'axes.spines.top':False,
        'axes.spines.left':False,'axes.edgecolor':'#D2DFE2','xtick.color':'#476070','ytick.color':'#476070'})
ink='#16364D';teal='#00796F';clay='#BF5526';blue='#356CA7';gray='#708596'
names={'qwen':'Qwen','smol':'SmolLM2'}
def save(name,rows):
    (T/(name+'.tex')).write_text(''.join(' & '.join(map(str,row))+r'\\'+'\n' for row in rows))
def plot(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(fig)
def main():
    s=pd.read_csv(ROOT/'summary.csv',float_precision='round_trip').set_index(['model','task','policy']).sort_index()
    r=pd.read_csv(ROOT/'risk.csv',float_precision='round_trip').set_index(['model','task']).sort_index()
    p=pd.read_csv(ROOT/'choices.csv',float_precision='round_trip')
    a=pd.read_csv(ROOT/'forecasts-evaluated.csv',float_precision='round_trip')
    pairs=[(k,t)for k in names for t in TASKS]
    labels={'random':'Random','oldest':'Oldest','newest':'Newest','norm':'KV norm','mass':'Prefill attention','attention':'Probe attention','frequency':'Demand only','flat':'Flat prior','shift':'Rotated prior','probe':'Direct probe','predict':'Forecast','oracle':'Best common'}
    rows=[]
    for policy,name in labels.items():
        row=[name]+[f'{s.loc[k,t,policy].mae:.4f}'for k,t in pairs]
        if policy=='predict':row[0]=r'\rowcolor{mist}\textbf{Forecast}'
        rows.append(row)
    rows.append(['Start revealed']+[f'{s.loc[k,t,"predict"].oracle_revealed:.4f}'for k,t in pairs])
    save('ffull',rows)
    rows=[];risk=[];detail=[]
    for k,t in pairs:
        q=s.loc[k,t,'predict'];z=r.loc[k,t]
        rows.append([names[k],t.title(),f'{100*q.concordance:.1f}',f'{100*q.oracle_hits:.1f}',f'{100*q.flip:.1f}',
                      f'{100*q.native:.1f}',f'{100*q.accuracy:.1f}',f'{q.regret:.4f}'])
        risk.append([names[k],t.title(),f'{z.selected_est:.4f}',f'{z.selected_actual:.4f}',int(z.approved),int(z.overshoot),int(z.can_delete),int(z.false_refusal)])
        detail.append([names[k],t.title(),f'{z.mae_all:.4f}',f'{z.mean_max_error:.4f}',int(z.confirmed),f'{q.regret:.4f}',f'{z.price_value_gap:.4f}'])
    save('fidelity',rows);save('frisk',risk);save('fdetail',detail)
    f=pd.read_csv(ROOT/'route-summary.csv')
    save('froute',[[names[z.model],z.status.title(),z.cases,z.first_miss,z.wrong_final_address,z.both_margins_safe,
                    f'{z.readout_abs:.3f}',f'{z.routing_abs:.3f}']for z in f.itertuples()])
    m=pd.read_csv(ROOT/'merges-by-block.csv')
    save('fmerge',[[names[z.model],int(z.block),f'{z.intact:.4f}',f'{z.residual:.4f}',int(z.above05),
                 int(z.flips),f'{z.merge:.4f}',f'{z.signed:.4f}',f'{z.realized:.4f}']for z in m.itertuples()])
    wait=pd.read_csv(ROOT/'waiting-summary.csv')
    save('fwait',[[names[z.model],z.task.title(),f'{z.gain:.4f}',f'{z.ceiling:.4f}',f'{z.predict_ceiling:.4f}',
                  int(z.should_wait),int(z.did_wait),f'{z.regret:.4f}']for z in wait.itertuples()])
    grid=p.pivot(index=['model','task','i','priority'],columns='policy',values='mae').reset_index()
    grid['layout']=grid.i//16
    lay=grid.groupby(['model','task','layout']).mean().reset_index()
    lay.to_csv(ROOT/'bylayout.csv',index=False)
    delta=[]
    for k,t in pairs:
        sub=lay[(lay.model==k)&(lay.task==t)]
        for b in ('random','attention','frequency','flat','probe'):
            d=sub.predict-sub[b]
            loo=(d.sum()-d)/3
            delta.append(dict(model=k,task=t,baseline=b,average=d.mean(),wins=int((d<-1.e-12).sum()),
                           min_loo=loo.min(),max_loo=loo.max()))
    pd.DataFrame(delta).to_csv(ROOT/'leave-one-out.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.85),sharex=True)
    fig.subplots_adjust(left=.1,right=.98,top=.76,bottom=.18,wspace=.34)
    plotsets=[('random','Random',gray,'x'),('attention','Probe attention',blue,'^'),('predict','Forecast',clay,'o'),('oracle','Best common',teal,'D')]
    for j,k in enumerate(names):
        h=ax[j];h.set_title(names[k],loc='left',fontsize=10,fontweight='bold')
        for i,t in enumerate(TASKS):
            h.axhline(2-i,color='#dce8eb',lw=1)
        for idx,(pol,label,c,mark) in enumerate(plotsets):
            h.scatter([s.loc[k,t,pol].mae for t in TASKS],np.array([2,1,0])+(1.5-idx)*.13,label=label,marker=mark,color=c,s=32,zorder=3)
        h.set_ylim(-.52,2.52);h.set_yticks([2,1,0],[t.title()for t in TASKS]);h.tick_params(length=0,pad=3)
        h.set_xlabel('Mean absolute probability change')
        h.grid(axis='x',lw=.6,color='#edf2f3');h.set_xlim(left=0,right=s.mae.max()*1.06)
        h.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4,bbox_to_anchor=(.5,1.02))
    plot(fig,'fforecast')
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.72),sharey=True,sharex=True)
    fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.77,wspace=.18)
    groups=[]
    for idx,t in enumerate(TASKS):
        h=axes[idx]
        for k,marker,c in [('qwen','o',teal),('smol','s',clay)]:
            subset=a[(a.task==t)&(a.model==k)].sort_values(['forecast','i','priority','a'])
            g=subset[['forecast','actual']].groupby(np.arange(len(subset))//128).mean()
            groups.append(g.assign(bin_no=np.arange(1,9),task=t,model=k))
            h.plot(g.forecast,g.actual,marker=marker,color=c,ms=4.3,lw=1.4,label=names[k])
        h.set_title(t.title(),fontweight='bold',size=10,loc='left')
        h.tick_params(length=0,pad=3);h.grid(color='#e1ebee',lw=.7)
    stats=pd.concat(groups);stats.to_csv(ROOT/'calibration-bins.csv',index=False)
    top=np.ceil(10*stats[['actual','forecast']].to_numpy().max())/10
    for h in axes:
        h.plot([0,top],[0,top],ls='--',color=gray,lw=.85,zorder=0,label='Exact forecast')
        h.set_xlim(-.01*top,1.02*top);h.set_ylim(-.01*top,1.02*top)
        h.xaxis.set_major_locator(MaxNLocator(nbins=4));h.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].set_ylabel('Measured effect')
    fig.text(.51,.033,'Forecast effect',ha='center',fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.06))
    plot(fig,'fcal')
    # Pairs have identical surviving source tokens but different deleted bits.
    src=pd.read_csv(ROOT/'merges-by-task.csv')
    fig,ax=plt.subplots(1,3,figsize=(7.15,2.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.98,top=.72,bottom=.22,wspace=.14)
    for h,t in zip(ax,TASKS):
        for k,marker,c in [('qwen','o',teal),('smol','s',clay)]:
            sub=src[(src.model==k)&(src.task==t)].sort_values('block')
            assert len(sub)==4 and (sub.n==128).all()
            h.plot(sub.block,sub.residual,marker=marker,color=c,ms=4.7,lw=1.4,label=names[k])
        h.set_xticks([1,2,3,4])
        h.set_ylim(0,1.10*src.residual.max())
        h.set_title(t.title(),fontweight='bold',size=10,loc='left')
        h.grid(axis='y',color='#e1ebee',lw=.7)
        h.yaxis.set_major_locator(MaxNLocator(nbins=4))
        h.tick_params(length=0,pad=3)
    ax[0].set_ylabel('Gap after deletion')
    fig.text(.51,.015,'Position of deleted line',ha='center',fontsize=9)
    fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.11))
    plot(fig,'fsource')
if __name__=='__main__':main()
