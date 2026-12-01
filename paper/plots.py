"""Run beside the data folder to redraw the two manuscript figures."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'axes.linewidth':0.7,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#1e292e',
                     'xtick.color':'#38474a','ytick.color':'#38474a','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
teal, ochre, gray = '#00776D','#A34827','#53626D'
def read(name):
    with (here/'data'/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def finish(fig,name):
    fig.savefig(here/(name+'.pdf'),metadata={'Title':name.replace('_',' '),'Creator':'Matplotlib'})
    plt.close(fig)

def panels(titles, height=2.88):
    fig,axes=plt.subplots(1,2,figsize=(6.55,height))
    fig.subplots_adjust(left=.105,right=.985,bottom=.22,top=.84,wspace=.44)
    for ax,title in zip(axes,titles):
        ax.set_title(title,loc='left',pad=10,fontweight='bold',color='#193438')
        ax.grid(axis='y',color='#D8DFDD',linewidth=.50)
        ax.set_axisbelow(True)
        ax.tick_params(length=3,width=.7)
    return fig,axes

fig,axes=panels(['a   Error against the fixed panel','b   Financial states represented'])
ax=axes[0]
ax.grid(False)
rows=read('subsampling')
xx=np.arange(len(rows))
ax.plot(xx,[float(v['rmse']) for v in rows],color=teal,marker='o',label='Measured RMS error',markersize=4,linewidth=1.6)
ax.plot(xx,[float(v['design_se']) for v in rows],color=ochre,linestyle='--',label='Design standard error',linewidth=1.1)
ax.set(xticks=xx,xticklabels=['1k','10k','100k','500k'],xlabel='Household pairs drawn',ylabel='CNY per household',ylim=(0,120))
ax.legend(frameon=False,loc='upper right',fontsize=7.8)
ax=axes[1]
rows=read('state_coverage')
for key,color,marker,label in [('all',gray,'s','All states'),('rare',ochre,'o','Rare states')]:
    sel=[r for r in rows if r['class_name']==key]
    ax.plot(range(len(sel)),[100*int(v['covered'])/int(v['possible']) for v in sel],marker=marker,color=color,markersize=3.8,lw=1.5,label=label)
ax.set(xticks=range(5),xticklabels=['100k','1m','2m','5m','10m'],xlabel='Profiles in nested draw',ylabel='States covered (%)',ylim=(0,109),yticks=[0,25,50,75,100])
ax.legend(frameon=False,loc='lower right',fontsize=8)
finish(fig,'scale')

fig,axes=panels(['a   Income tertile','b   Net-wealth tertile'],height=2.64)
fig.subplots_adjust(left=.12,right=.985,bottom=.30,top=.84,wspace=.42)
rows=read('forecast_groups')
for ax,dim in zip(axes,('income','wealth')):
    reference=[float(v['mae_cny']) for v in rows if v['policy']=='Optimizer' and v['dimension']==dim]
    ax.axhline(0,color=gray,lw=.85)
    for policy,color,offset,marker in [('4B',ochre,-.08,'s'),('9B',teal,.08,'o')]:
        vals=[float(v['mae_cny']) for v in rows if v['policy']==policy and v['dimension']==dim]
        ax.scatter(np.arange(3)+offset,np.array(vals)-reference,s=28,color=color,marker=marker,label=policy,zorder=3)
    ax.set(xticks=range(3),xticklabels=['Low','Middle','High'],xlim=(-.40,2.4),ylim=(-8500,6500),yticks=[-8000,-4000,0,4000],yticklabels=['−8,000','−4,000','0','4,000'])
axes[0].set_ylabel('MAE difference (CNY)')
handles,labels=axes[1].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.50,.01))
finish(fig,'forecast')
