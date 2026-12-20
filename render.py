"""Produce manuscript tables and vector figures from a complete analysis."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import panel, expected, ROOT
from decisions import RULES
from protocol import MODELS
from secondary import FLAGGED

MAT = ROOT.parent/'submission'/'source'
if not (MAT/'manuscript.tex').is_file():
    MAT = ROOT/'paper'  # Standalone replication archive
MAT.mkdir(parents=True, exist_ok=True)
DATA = ROOT/'results'
COLORS = ['#005B83','#DC7121','#237D63','#71427B']
M = dict(zip(MODELS, ['TabPFN-3','TabICLv2','Logistic','LightGBM']))
NAMES = ['Default','Prior','Holdout','OOF','Youden','Fidelity','Mean','Switch','Transport']
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#77818A',
    'xtick.color':'#203341','ytick.color':'#203341','axes.labelcolor':'#203341',
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':10})


def save(fig,name):
    fig.savefig(MAT/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def plots(dest):
    x=pd.read_csv(dest/'paired_sources.csv')
    p=pd.read_csv(dest/'primary.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,3.0),gridspec_kw={'width_ratios':[1,1.08]})
    fig.subplots_adjust(wspace=.71)
    a.axhline(0,c='#82919A',lw=.75)
    a.axvline(0,c='#82919A',lw=.75)
    mask=(x.natural<0)&(x.five>0)
    a.scatter(x.natural,x.five,c=np.where(mask,COLORS[0],'#97A9B2'),s=24,
              edgecolor='white',lw=.5,zorder=2)
    a.set_title('(a)  Source-level differences',pad=10)
    a.set_xlabel('Prior − OOF, natural context')
    a.set_ylabel('Prior − OOF, 5% context')
    a.margins(.12)
    b.axvline(0,lw=.8,c='#82919A')
    for i,r in enumerate(p.itertuples()):
        b.plot([r.low,r.high],[i,i],lw=2,c=COLORS[0],solid_capstyle='round')
        b.plot(r.delta,i,'o',ms=6,color=COLORS[0] if r.holm<.05 else 'white',
               markeredgecolor=COLORS[0])
    b.set_yticks(range(6),['1   U − D','2   U − V','3   U − V','4   Change','5   N − C','6   T − V'])
    b.set_ylim(5.55,-.55)
    b.set_xlabel('Mean difference in macro-F1')
    b.set_title('(b)  Planned comparisons',pad=10)
    b.grid(axis='x',alpha=.13)
    save(fig,'paired')
    sw=pd.read_csv(dest/'sweep.csv')
    sw=sw[sw.panel=='external'].groupby(['model','prevalence','rule']).score.mean().unstack()
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.95),sharey=True)
    for i,m in enumerate(MODELS):
        v=sw.loc[m]
        for ax,base in ((a,'default'),(b,'oof')):
            ax.plot(v.index*100,v.uniform-v[base],marker=['o','s','^','D'][i],lw=1.6,
                    markersize=4,color=COLORS[i],label=M[m])
    for ax,title in [(a,'(a)  Prior minus default'),(b,'(b)  Prior minus OOF')]:
        ax.set_title(title,pad=8)
        ax.axhline(0,c='#77818A',lw=.9)
        ax.set_xscale('log')
        ax.set_xticks([1,2,5,10,20,35,50],['1','2','5','10','20','35','50'])
        ax.minorticks_off()
        ax.grid(axis='y',alpha=.16)
        ax.set_xlabel('Evaluation prevalence (%)')
    a.set_ylabel('Difference in macro-F1')
    fig.legend(*a.get_legend_handles_labels(),frameon=False,ncol=4,loc='lower center',
               bbox_to_anchor=(.5,-.21))
    save(fig,'prevalence')
    s=pd.read_csv(dest/'by_source.csv')
    s=s[(s.panel=='external') & s.regime.isin(['natural','five'])]
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.9),sharex=True,sharey=True)
    limits=[min(s.observed_gain.min(),s.forecast.min())-.02,max(s.observed_gain.max(),s.forecast.max())+.02]
    for ax,regime,name in zip(axs,['natural','five'],['(a)  Natural context','(b)  5% context']):
        t=s[s.regime==regime]
        ax.plot(limits,limits,lw=.9,color='#57626A',ls='--')
        ax.axhline(0,color='#99A5AC',lw=.7)
        ax.axvline(0,color='#99A5AC',lw=.7)
        for i,m in enumerate(MODELS[:2]):
            u=t[t.model==m]
            ax.scatter(u.forecast,u.observed_gain,c=COLORS[i],marker=['o','^'][i],
                       s=21,label=M[m],edgecolors='white',linewidths=.35,alpha=.86)
        ax.set_xlabel('Forecast gain')
        ax.set_title(name,pad=8)
    axs[0].set_ylabel('Observed gain')
    axs[1].legend(frameon=False,loc='lower right',fontsize=8)
    save(fig,'forecast')


def table(file, spec, headers, rows, size='small'):
    def line(cells):
        return ' & '.join(str(c) for c in cells)+r' \\'
    lines = [r'{\%s\setlength{\tabcolsep}{4pt}'%size,
             r'\begin{tabular}{@{}'+spec+r'@{}}\toprule',line(headers),r'\midrule']
    lines += [line(row) if row else r'\midrule' for row in rows]
    lines += [r'\bottomrule\end{tabular}}']
    (MAT/(file+'.tex')).write_text('\n'.join(lines)+'\n')


def make_tables(dest):
    p=pd.read_csv(dest/'primary.csv')
    s=pd.read_csv(dest/'summary.csv').set_index(['panel','regime','model'])
    ms=pd.read_csv(dest/'mechanism.csv').set_index(['panel','regime','model'])
    rows=[]
    for i,r in enumerate(p.itertuples()):
        rows.append([i+1,f'{r.delta:+.4f}',f'[{r.low:+.4f}, {r.high:+.4f}]',
                     f'{r.wins}/{r.losses}',f'{r.p:.5f}',f'{r.holm:.5f}'])
    table('tests','crcrrr',['ID','Mean','95\\% interval','+/--','Raw $p$','Holm $p$'],rows)
    for group,name in [('external','scores'),('dev','development')]:
        rows=[]
        for arm,tag in [('five','5\\%'),('natural','Nat.'),('natural_only','Other')]:
            if rows: rows.append(None)
            for model in MODELS:
                r=s.loc[group,arm,model]
                rows.append([tag,M[model]]+['%.3f'%r[k] for k in RULES])
        table(name,'ll'+'r'*len(RULES),['Mix','Learner','D','U','H','V','J','F','B','S','T'],rows,'footnotesize')
    rows=[]
    for arm in ['five','natural']:
        if rows: rows.append(None)
        for model in MODELS:
            r=ms.loc['external',arm,model]
            rows.append(['5\\%' if arm=='five' else 'Nat.',M[model],
                '%.3f'%r.auroc,'%.3f'%r.ap,'%+.3f'%r.brier_diff,
                '%+.3f'%r.nll_diff,'%.3f'%r.prior_error,'%+.3f'%r.target_term,
                '%+.3f'%r.residual])
    table('diagnostics','llrrrrrrr',
          ['Mix','Learner','AUC','AP','$\\Delta$BS','$\\Delta$LL','MAE','K$-$V','U$-$K'],rows,'footnotesize')
    u=pd.read_csv(dest/'sensitivity.csv')
    z=pd.read_csv(dest/'checks.csv')
    names=['Derived target','Other target','Each ID','Caution filter','Wider groups']
    rows=[]
    for n,(_,r) in zip(names, list(u.iterrows())+[list(z.iterrows())[i] for i in [0,2]]):
        rows.append([n,int(r.iloc[1])]+['%+.3f'%v for v in r.iloc[2:]])
    for f,n in [(min,'Seed minima'),(max,'Seed maxima')]:
        rows.append([n,'51']+['%+.3f'%f(z.iloc[3:,j]) for j in range(2,8)])
    table('robustness','lrrrrrrr',['Grouping','$n$','1','2','3','4','5','6'],rows,'footnotesize')


if __name__=='__main__':
    if len(pd.read_csv(DATA/'files.csv'))!=len(list(expected(panel()))):
        raise ValueError('incomplete results')
    make_tables(DATA)
    plots(DATA)
