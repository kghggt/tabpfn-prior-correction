"""Screen before fitting. The frozen followup.csv is the definitive manifest."""
import pandas as pd
from protocol import ROOT, screen, load
from replication import IDS

SKIP={41946:'earlier study: sick source',43947:'earlier study: KDDCup09 source',43973:'earlier study: phoneme source',
      43890:'target derived from included ugpa',43892:'target derived from included income96',
      802:'longitudinal records with explicit case number',
      43974:'large transfer incomplete at design freeze',43977:'large transfer incomplete at design freeze'}

def inspect(i):
    if i in [43974,43977]:return dict(id=i,source=str(i),reason=SKIP[i])
    row=screen(i)
    row['panel']='followup'
    if i in SKIP: row['reason']=SKIP[i]
    elif not row['reason'] and not row['paired']: row['reason']='no paired arm'
    if not row['reason']:
        x,y,_=load(i)
        for c in x:
            z=x[c]
            if pd.api.types.is_numeric_dtype(z) and not z.isna().any():
                a,b=z[y==0],z[y==1]
                if a.max()<b.min() or b.max()<a.min():
                    row['reason']='perfect single feature threshold '+c
            if 1<z.nunique(dropna=False)<min(100,len(z)/8):
                if pd.Series(y).groupby(z,dropna=False).nunique().max()==1:
                    row['reason']='deterministic feature '+c
    return row
if __name__=='__main__':
    df=pd.DataFrame([inspect(i) for i in IDS])
    print(df[['id','dataset','reason']].to_string(index=False))
    print(sum(df.reason==''))
    df.to_csv(ROOT/'cache'/'extra.csv',index=False)
