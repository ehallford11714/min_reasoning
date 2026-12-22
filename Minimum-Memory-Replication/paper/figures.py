"""Redraw article figures from the analysis CSV tables."""
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import sys
D=Path('../results/analysis')
Path('figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['IBM Plex Sans','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,'text.color':'#173248',
                    'axes.labelcolor':'#173248','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                    'axes.edgecolor':'#D2DFE2','xtick.color':'#476070','ytick.color':'#476070'})
ink='#16364D';teal='#00796F'; clay='#BF5526'; blue='#356CA7'; gray='#6F8592'
names={'gpt':'GPT-2','instruct':'SmolLM-I','base':'SmolLM2','coder':'Qwen-Coder'}
def cycle():
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.52))
    fig.subplots_adjust(left=0,right=1,top=.84,bottom=.02,wspace=.12)
    for j,ax in enumerate(axs):
        ax.set_title(['A    Offline conflicts','B    Online transitions'][j],loc='center',fontweight='bold',size=10,pad=6)
        ax.axis('off');ax.set_xlim(-1.6,1.6); ax.set_ylim(-1.39,1.39);ax.set_aspect('equal')
        pos=np.array([[np.sin(i*np.pi/4),np.cos(i*np.pi/4)] for i in range(8)])
        for i,(x,y) in enumerate(pos):
            if j:
                ax.annotate('',xy=pos[(i+1)%8],xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=gray,lw=1.2,shrinkA=11,shrinkB=11,mutation_scale=11))
            elif i<4:
                ax.plot([x,-x],[y,-y],color='#839EA8',lw=1.1,ls=(0,(3,2)),zorder=-1)
            ax.scatter([x],[y],s=305,c=[ink if j else teal if i<4 else clay],zorder=3)
            ax.text(x,y,str(i),ha='center',va='center',color='white',size=9,weight='bold',zorder=4)
        if j:
            ax.text(0,0,'8 states',ha='center',va='center',fontsize=10,weight='bold')
            ax.text(.28,1,'output 0',size=8,va='center');ax.text(.28,-1,'output 1',size=8,va='center')
        else:
            ax.text(0,0,'2 colors',ha='center',va='center',fontsize=10,weight='bold',bbox=dict(fc='white',ec='none',pad=2.7))
    fig.savefig('figures/cycle.pdf');plt.close(fig)
def clean(ax):
    ax.grid(axis='y',lw=.6,color='#DCE5E6');ax.set_axisbelow(True);ax.tick_params(length=0,pad=4,labelsize=8)
def oracle():
    f=pd.read_csv(D/'minima.csv')
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.88),sharey=True)
    fig.subplots_adjust(top=.84,bottom=.28,left=.08,right=.985,wspace=.15)
    for ax,family,title in zip(axs,['direct','repeat','alias'],['Independent','Repeated','Alias']):
        s=f.loc[(f.model!='pilot')&(f['style']=='joint')&(f.family==family)]
        z=s.groupby('eps')[['known_b','b','br']].mean()
        for k,c,mark,label in [('br',clay,'^','Original states'),('b',teal,'o','Free reader'),('known_b',blue,'s','Question known')]:
            ax.plot(range(len(z)),z[k],c=c,lw=1.5,marker=mark,ms=4.5,label=label)
        ax.set(title=title,ylim=(-.1,4.2),yticks=[0,1,2,3,4],xticks=range(4),xticklabels=['.01','.05','.10','.20'])
        ax.title.set_size(10);ax.title.set_weight('bold');clean(ax)
    axs[0].set_ylabel('Mean fixed bits');axs[1].set_xlabel('Uniform error tolerance')
    fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='lower center',fontsize=8.5)
    fig.savefig('figures/oracle.pdf');plt.close(fig)
def ranks():
    s=pd.read_csv(D/'summary.csv');s=s[s.split=='test']
    fig,axs=plt.subplots(1,4,figsize=(7.1,2.82),sharey=True)
    fig.subplots_adjust(top=.83,bottom=.28,left=.09,right=.985,wspace=.14)
    high=s[(s.model!='pilot')&s.codec.str.contains('pca|shade|random')].mae.max()
    for ax,(m,title) in zip(axs,names.items()):
        f=s[s.model==m].set_index('codec')
        for k,c,mark,label in [('random',gray,'^','Random'),('pca',blue,'s','PCA'),('shade',teal,'o','Shade')]:
            ax.plot(range(3),[f.loc[k+str(i),'mae'] for i in [8,16,32]],c=c,lw=1.6,marker=mark,ms=4.5,label=label)
        ax.axhline(.05,c=clay,lw=1,ls=(0,(3,2)),label='Error target')
        ax.set(title=title,ylim=(-.006,high*1.09),xticks=range(3),xticklabels=['8','16','32'])
        ax.title.set_size(10);ax.title.set_weight('bold');clean(ax)
    axs[0].set_ylabel('Mean absolute error')
    fig.text(.54,.13,'Stored coordinates per 64-dimensional vector',ha='center',fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=4,loc='lower center',fontsize=8.5)
    fig.savefig('figures/ranks.pdf');plt.close(fig)
if __name__=='__main__':
    cycle()
    if '--cycle' not in sys.argv: oracle(); ranks()
