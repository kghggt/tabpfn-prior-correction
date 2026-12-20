"""Additional candidate tasks for the interval analysis."""
import concurrent.futures
import sys
import pandas as pd
from protocol import ROOT, screen
from fetch import fetch

IDS=[735,741,772,802,841,881,914,976,1024,1453,1547,40680,40693,40706,
     40922,41160,41162,41946,42192,42493,42738,43551,43607,43890,43892,43900,
     43901,43946,43947,43958,43973,43974,43977,43980]
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for i,n,_ in pool.map(fetch,IDS): print(i,n,flush=True)
    df=pd.DataFrame([screen(i) for i in IDS])
    df['panel']='followup'
    df.to_csv(ROOT/'cache'/'followup.csv',index=False)
    print(df[['id','dataset','paired','reason']].to_string(index=False))
