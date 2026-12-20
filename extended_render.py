"""Manuscript tables and plots for the additional studies."""
from extend_tables import read
from interval import POLICIES
from render import MAT,save,COLORS,plt,M
import numpy as np
import sys

def table(title,body,dest,cols):
    lines=[r'{\footnotesize\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{@{}'+cols+r'@{}}\toprule',
           ' & '.join(title)+r' \\',r'\midrule']
    for row in body:
        lines.append(' & '.join(row)+r' \\' if row else r'\midrule')
    lines.append(r'\bottomrule\end{tabular}}')
    (MAT/(dest+'.tex')).write_text('\n'.join(lines)+'\n')

def follow():
    z=read('follow_summary').set_index('model')
    alt=read('adaptive_summary').set_index('model')
    rows=[]
    for model in ['pfn','icl','lr','lgb']:
        rows.append([M[model]]+[f"{z.loc[model,'loss_'+k]:.4f}" for k in POLICIES])
    for name,df,key in [('Max. loss',z,'loss'),('Floor',z,'floor'),('Observed',z,'observed'),('OOF ref.',alt,'adaptive')]:
        rows.append(None)
        for g in ['N','C']:
            rows.append([g+', '+name]+[f"{df.loc[g,key+'_'+k]:.4f}" for k in POLICIES])
    table(['Outcome']+list(POLICIES),rows,'interval-scores','lrrrrrrrr')
    tests=read('follow_tests')
    rows=[]
    for r in tests.itertuples():
        rows.append([r.contrast[0],f'{r.delta:+.4f}',f'[{r.low:+.4f}, {r.high:+.4f}]',
                     f'{r.wins}/{r.losses}',f'{r.p:.5f}',f'{r.holm:.5f}'])
    table(['Reference',r'Loss difference','95\\% interval','+/--',r'Raw $p$',r'Holm $p$'],rows,'interval-tests','lrrcrr')
    d=read('follow_cells')
    n=d[d.model.isin(['pfn','icl'])]
    delta=read('follow_deltas')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.82),gridspec_kw={'width_ratios':[1,1.38]})
    fig.subplots_adjust(wspace=.57)
    a.plot([5,50],[5,50],c='#77818A',lw=.9,ls='--')
    for j,m in enumerate(['pfn','icl']):
        s=n[n.model.eq(m)].dropna()
        a.scatter(100*s.valid_root,100*s.test_root,s=13,color=COLORS[j],alpha=.68,lw=0,label=M[m])
    a.set(xlabel='OOF switch point (%)',ylabel='Test switch point (%)',xlim=(4,51),ylim=(4,51),xticks=[5,20,35,50],yticks=[5,20,35,50])
    a.set_title('(a) Transfer of a tie')
    a.legend(frameon=False,fontsize=7,loc='upper left')
    b.axvline(0,c='#82919A',lw=.9)
    for j,r in enumerate(tests.itertuples()):
        data=np.sort(delta[r.contrast].to_numpy())
        b.scatter(data,j+np.sin(np.arange(len(data))*2.4)*.15,c='#8197A7',alpha=.8,s=10,lw=0)
        b.plot([r.low,r.high],[j,j],lw=2,c=COLORS[0])
        b.scatter(r.delta,j,s=24,color=COLORS[1],edgecolor='white',lw=.5,zorder=4)
    b.set(yticks=np.arange(6),yticklabels=['U','V','J','G','A','W'],ylim=(5.5,-.6),
          xlabel='Reference loss minus R loss')
    b.set_title('(b) Task-level differences')
    save(fig,'switchpoints')

def sweep():
    s=read('sweep_summary')
    rows=[]
    for g in ['N','C']:
        if rows: rows.append(None)
        for row in s[s.model==g].to_dict('records'):
            rows.append([g,f"{100*row['train']:.0f}\\%"]+[f"{row[k]:.4f}" for k in ['uniform','oof','youden','transport']]+
                        [f"{row[k]:+.4f}" for k in ['gap','matched_gap']])
    table(['Group','Train','U','V','J','T','U$-$V','Matched U$-$V'],rows,'refits','lrrrrrrr')

if __name__=='__main__':
    follow()
    if '--follow' not in sys.argv: sweep()
