"""Reproducible illustrations and tables for interval certificates and deployment."""
import numpy as np
import pandas as pd
from extended_render import table
from render import plt,save,COLORS
from protocol import ROOT
from interval import grid
from decisions import macro,partitions,rates
from certified import solve
from pilot import bounds
R=ROOT/'results'

def export_curves():
    p=grid(1024,.01,.5)
    vals=macro(np.array([0,.71,1.,1.]),np.array([0,.06,.19,1.]),p)
    env=vals.max(axis=1)
    curves=[(p[:,0],env-vals[:,2],env-vals[:,1])]
    worst=pd.read_csv(R/'fallback.csv').nlargest(1,'gain').iloc[0]
    assert (worst.id,worst.seed,worst.model,worst.x)==(43980,203,'pfn',1)
    with np.load(ROOT/'runs'/'follow'/'43980_203_five.npz') as z:
        y,q=z['y_train'],z['pfn_oof']
    lo,hi=bounds(1)
    c,status,b,e=solve(y,q,lo,hi)
    assert status=='grid' and c!=e
    p=grid(1024,lo,hi)
    _,t,f=partitions(y,q)
    env=macro(t,f,p).max(1)
    curves.append((p[:,0],*(env-macro(*rates(y,q,v),p[:,0]) for v in (e,c))))
    pd.concat([pd.DataFrame(dict(panel=i,p=p,endpoint=x,interior=y))
               for i,(p,x,y) in enumerate(curves)]).to_csv(R/'figure_certificate.csv',index=False)

def example():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.65))
    fig.subplots_adjust(wspace=.36)
    data=pd.read_csv(R/'figure_certificate.csv',float_precision='round_trip')
    curves=[(r.p,r.endpoint,r.interior) for _,r in data.groupby('panel')]
    curves=[tuple(np.asarray(k) for k in row) for row in curves]
    for j,(a,(p,x,y)) in enumerate(zip(axes,curves)):
        a.set_xscale('log')
        for z,color,line,lab in zip((x,y),COLORS,['-','--'],['Endpoint choice','Interior check']):
            a.plot(100*p,z,c=color,lw=1.9,ls=line,label=lab)
            a.scatter([100*p[0],100*p[-1]],[z[0],z[-1]],s=16,c=color,zorder=4)
        a.axhline(max(x[0],x[-1]),lw=.9,ls=':',c='#647784')
        a.set_title(['(a) Three score bins','(b) Wine, one pilot positive'][j])
        a.set_xlabel('Positive prevalence (%)')
        ticks=[[1,2,5,10,20,50],[.1,.2,.5,1,2,5]][j]
        a.set_xticks(ticks,[str(k) for k in ticks])
        a.set_ylim(-.002,x.max()*1.1)
    axes[0].set_ylabel('Validation regret')
    axes[0].legend(frameon=False,fontsize=7,loc='upper right')
    save(fig,'certificate')

def results():
    d=pd.read_csv(R/'pilot_summary.csv')
    z=pd.read_csv(R/'temporal_tasks.csv')
    n=z[z.family.eq('N')].copy()
    n['gain']=n.observed_R-n.observed_V
    a=n[n.arm=='five'].set_index('task').gain.sort_values()
    b=n[n.arm=='natural'].set_index('task').gain.loc[a.index]
    labels={'bike':'DC bike','seoul':'Seoul bike','air':'Air quality','parking':'Parking',
            'bank':'Bank','beijing':'Beijing','energy':'Energy','metro':'Traffic',
            'occupancy':'Occupancy','gas':'Gas sensors'}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.15,3.05))
    fig.subplots_adjust(wspace=.67)
    for j,(k,lab) in enumerate([('V','Source V'),('R','Fixed R'),('Point','Pilot point'),('Pilot','Pilot interval')]):
        ax.plot(100*d.p,d[k],color=COLORS[j],lw=1.5,marker=['s','o','x','+'][j],
                markersize=4,label=lab,ls=['--','-',':','-.'][j])
    ax.set(xscale='log',ylabel='Mean loss to hindsight',xlabel='Positive prevalence (%)',ylim=(.012,.117))
    ax.set_xticks([1,2,5,10,20,50],['1','2','5','10','20','50'])
    ax.legend(frameon=False,fontsize=7,loc='upper center',ncol=2,bbox_to_anchor=(.5,-.27))
    ax.set_title('(a) Independent pilot counts')
    y=np.arange(10)
    bx.axvline(0,color='#647784',lw=.8)
    bx.hlines(y,a,b,color='#b2bec6',lw=1.2)
    bx.scatter(a,y,color=COLORS[0],s=24,label='5% training',zorder=3)
    bx.scatter(b,y,color=COLORS[1],marker='D',s=17,label='Natural training',zorder=3)
    bx.set_yticks(y,[labels[i] for i in a.index],fontsize=8)
    bx.set_xlabel('Future macro-F1, R minus V')
    bx.set_title('(b) Later observations')
    bx.legend(frameon=False,fontsize=7,loc='upper center',ncol=2,bbox_to_anchor=(.49,-.27))
    save(fig,'deployment')
    f=pd.read_csv(R/'temporal_summary.csv').set_index(['family','arm'])
    rows=[]
    names={'D':'D','U':'U','V':'V','J':'J','G':'G','A':'A','LinAvg':'Mean prevalence utility',
           'LogAvg':'Mean log-odds utility','W':'W','R':'R','T':'T','Point':'Pilot point','Pilot':'Pilot interval'}
    for k,label in names.items():
        if k in ['G','T','Point']:rows.append(None)
        rows.append([label]+[f"{f.loc[(group,arm),metric+'_'+k]:.4f}" for metric in ['observed','loss']
                     for group in ['N','C'] for arm in ['five','natural']])
    table(['Policy','N5','Nnat','C5','Cnat','N5','Nnat','C5','Cnat'],rows,'time-results','lrrrrrrrr')
    rows=[[f"{100*r.p:.0f}\\%",*[f'{v:.5f}' for v in [r.V,r.R,r.Point,r.Pilot]]] for r in d.itertuples()]
    table(['Prevalence','V','R (fixed)','Pilot point','Pilot interval'],rows,'pilot-results','lrrrr')

    from render import MAT
    tab=MAT/'time-results.tex'
    text=tab.read_text().replace('Policy & N5',r''' & \multicolumn{4}{c}{Future macro-F1} & \multicolumn{4}{c}{Maximum loss}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Policy & N5''')
    tab.write_text(text)

def datasets():
    sources=pd.read_csv(ROOT/'uci_sources.csv')
    d=sources.merge(pd.read_csv(ROOT/'temporal.csv'),on='task',validate='one_to_one')
    assert len(d)==10
    rows=[]
    for r in d.itertuples():
        name=r'\href{https://doi.org/'+r.doi+'}{'+r.label+'}'
        event=r.event
        if r.task not in ('bank','gas','occupancy'):
            event+=' $>'+f'{r.cutoff:.5g}'+'$'
        rows.append([name,event]+[f'{100*v:.1f}' for v in [r.source_rate,r.pilot_rate,r.future_rate]])
    table(['Collection','Event','Early','Pilot','Future'],rows,'time-inputs','llrrr')

if __name__=='__main__':
    import sys
    if '--raw' in sys.argv: export_curves()
    datasets()
    example()
    results()
