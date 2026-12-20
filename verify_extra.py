"""Independent checks using sklearn ROC counts, a confusion-count objective
and a denser evaluation grid. No use of partitions() or macro()."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from additions import RES
from protocol import ROOT,MODELS,SEEDS

def fscore(t,f,p):
    tp=p*t
    fp=(1-p)*f
    fn=p*(1-t)
    tn=(1-p)*(1-f)
    return (2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))/2

def operating(y,q,c):
    a=q>c
    return np.sum(a*y)/np.sum(y),np.sum(a*(1-y))/np.sum(1-y)

def line(n):
    odds=np.geomspace(1/19,1,n+1)
    return (odds/(1+odds))[:,None]

def oracle(y,q,p):
    f,t,_=roc_curve(y,q,drop_intermediate=False)
    return fscore(t,f,p)

def verify(tag):
    df=pd.read_csv(RES/(tag+'_cells.csv'),float_precision='round_trip')
    if tag=='sweep': df=df[df.seed==SEEDS[0]]
    n=0
    err=griderr=0.
    for (did,s,tr),block in df.groupby(['id','seed','train']):
        arm='five' if tag=='follow' else str(round(tr*100))
        with np.load(ROOT/'runs'/tag/f'{did}_{s}_{arm}.npz') as npz:
            d=dict(npz)
        y=d['y_test']
        for row in block.to_dict('records'):
            m=row['model']
            q=d[m+'_test']
            if tag=='follow':
                p=line(512)
                envelope=oracle(y,q,p).max(axis=1,keepdims=True)
                yt=d['y_train']
                qt=d[m+'_oof']
                a=oracle(yt,qt,line(256))
                loss=(a.max(axis=1,keepdims=True)-a).max(axis=0)
                chosen=fscore(*operating(yt,qt,row['cut_R']),line(256))
                regret=(a.max(axis=1,keepdims=True)-chosen).max()
                err=max(err,abs(regret-loss.min()))
                w=fscore(*operating(yt,qt,row['cut_W']),line(256))
                err=max(err,abs(a.min(axis=0).max()-w.min()))
                if s==SEEDS[0]:
                    dense=line(2048)
                    env=oracle(y,q,dense).max(axis=1,keepdims=True)
            for k,c in row.items():
                if not k.startswith('cut_'): continue
                name=k[4:]
                t,f=operating(y,q,c)
                if tag=='follow':
                    g=(envelope-fscore(t,f,p)).max()
                    err=max(err,abs(g-row['loss_'+name]))
                    if s==SEEDS[0]:
                        g2=(env-fscore(t,f,dense)).max()
                        griderr=max(griderr,abs(g2-g))
                else:
                    err=max(err,abs(row[name]-fscore(t,f,y.mean())),
                            abs(row['matched_'+name]-fscore(t,f,tr)))
                n+=1
    assert err<1e-11 and griderr<np.log(19)/4096+1e-12
    return dict(decisions=n,max_error=err,max_refinement=griderr)

if __name__=='__main__':
    data={tag:verify(tag) for tag in ['follow','sweep']}
    print(data)
    (RES/'extended_checks.json').write_text(json.dumps(data,indent=2)+'\n')
