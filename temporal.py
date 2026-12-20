"""Fixed calendar splits. Input files are read-only. No new model hyperparameters."""
from io import BytesIO
import argparse
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd
from temporal_fetch import BASE,SOURCES
from protocol import ROOT,MODELS,SEEDS

NAMES=tuple(SOURCES)
RUN=ROOT/'runs'/'temporal'
def input_file(name):
    return BASE/(name+'.zip')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name):
    path=input_file(name)
    z=ZipFile(path)
    def csv(member,**kw):return pd.read_csv(z.open(member),**kw)
    if name=='gas':
        from sklearn.datasets import load_svmlight_file
        import re
        tables=[]
        for k in range(1,11):
            member=next(f for f in z.namelist() if re.search(r'(?:^|/)batch'+str(k)+r'\.dat$',f,re.I) and '__MAC' not in f)
            X,y=load_svmlight_file(BytesIO(z.read(member)),n_features=128,zero_based=False)
            tables.append(pd.DataFrame(X.toarray()).assign(batch=k,label=y))
        d=pd.concat(tables,ignore_index=True)
        t=d.pop('batch')
        y=d.pop('label').eq(1).astype(int)
        d.columns=['sensor_'+str(c) for c in d]
        return d,t,y,None
    if name=='bank':
        z=ZipFile(BytesIO(z.read('bank-additional.zip')))
        d=csv('bank-additional/bank-additional-full.csv',sep=';')
        d=d.drop(columns='duration')
        y=d.pop('y').eq('yes').astype(int)
        return d,pd.Series(np.arange(len(d))),y,None
    site=None
    if name=='bike':
        d=csv('hour.csv')
        time=pd.to_datetime(d.pop('dteday'))+pd.to_timedelta(d.hr,unit='h')
        raw=d.pop('cnt')
        d=d.drop(columns=['instant','casual','registered','hr','mnth','weekday'])
    elif name=='seoul':
        d=csv('SeoulBikeData.csv',encoding='latin1')
        time=pd.to_datetime(d.pop('Date'),dayfirst=True)+pd.to_timedelta(d.pop('Hour'),unit='h')
        raw=d.pop('Rented Bike Count')
    elif name=='energy':
        d=csv('energydata_complete.csv').drop(columns=['rv1','rv2'])
        time=pd.to_datetime(d.pop('date'))
        raw=d.pop('Appliances')
    elif name=='occupancy':
        d=pd.concat([csv(f,index_col=0) for f in z.namelist() if f.endswith('.txt')],ignore_index=True)
        time=pd.to_datetime(d.pop('date'))
        raw=d.pop('Occupancy')
    elif name=='beijing':
        z=ZipFile(BytesIO(z.read('PRSA2017_Data_20130301-20170228.zip')))
        d=pd.concat([csv(f) for f in z.namelist() if f.endswith('.csv') and
                     ('_Aotizhongxin_' in f or '_Changping_' in f)],ignore_index=True)
        time=pd.to_datetime(d[['year','month','day','hour']])
        raw=d['PM2.5']
        site=d.station
        d=d[['TEMP','PRES','DEWP','RAIN','wd','WSPM']].copy()
    elif name=='air':
        d=csv('AirQualityUCI.csv',sep=';',decimal=',').dropna(subset=['Date','Time']).replace(-200,np.nan)
        time=pd.to_datetime(d.Date+' '+d.Time,format='%d/%m/%Y %H.%M.%S')
        raw=d['CO(GT)']
        d=d[[k for k in d if k.startswith('PT08') or k in ['T','RH','AH']]].copy()
    elif name=='metro':
        d=csv(z.namelist()[0],compression='gzip').drop_duplicates('date_time').reset_index(drop=True)
        time=pd.to_datetime(d.pop('date_time'))
        raw=d.pop('traffic_volume')
    elif name=='parking':
        d=csv('dataset.csv')
        time=pd.to_datetime(d.pop('LastUpdated'))
        raw=d.pop('Occupancy')/d.Capacity
    else:raise KeyError(name)
    d['clock_hour']=time.dt.hour+time.dt.minute/60
    d['day_week']=time.dt.dayofweek
    d['month_num']=time.dt.month
    return d,time,raw,site

def data(name):
    d,t,y,site=read(name)
    assert d.index.equals(y.index) and t.notna().all()
    unique=np.sort(t.unique())
    first,last=unique[int(.6*len(unique))],unique[int(.7*len(unique))]
    use=y.notna() & np.isfinite(y)
    if site is not None:
        use &= np.where(t<first,site=='Aotizhongxin',site=='Changping')
    d,t,y=[v[use].reset_index(drop=True) for v in [d,t,y]]
    for k in d:
        if not pd.api.types.is_numeric_dtype(d[k]):
            d[k]=d[k].astype('string').fillna('__NA__').astype(object)
    groups=[np.flatnonzero(g) for g in [t<first,(t>=first)&(t<last),t>=last]]
    a,b,c=groups
    assert t.iloc[a].max()<t.iloc[b].min() and t.iloc[b].max()<t.iloc[c].min()
    binary=name in ('bank','occupancy','gas')
    cutoff=.5 if binary else y.iloc[a].quantile(.8)
    y=(y>cutoff).to_numpy(dtype=int)
    info=dict(task=name,digest=digest(input_file(name)),features=len(d.columns),cutoff=cutoff,
              first=str(first),last=str(last),source=len(a),pilot=len(b),future=len(c),
              source_rate=y[a].mean(),pilot_rate=y[b].mean(),future_rate=y[c].mean())
    return d,y,groups,info

def split(y,groups,seed):
    a,b,c=groups
    rng=np.random.default_rng(seed)
    pilot=rng.choice(b,100,replace=False)
    test=rng.choice(c,600,replace=False)
    natural=rng.choice(a,800,replace=False)
    five=rng.permutation(np.r_[rng.choice(a[y[a]==1],40,replace=False),
                                rng.choice(a[y[a]==0],760,replace=False)])
    assert min(y[natural].sum(),800-y[natural].sum())>=5
    return {'five':five,'natural':natural},pilot,test

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',action='store_true')
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    a=ap.parse_args()
    if a.manifest:
        r=pd.DataFrame([data(n)[3] for n in NAMES])
        r.to_csv(ROOT/'cache'/'time_screen.csv',index=False)
        print(r.drop(columns=['digest']).to_string(index=False))
        return
    from runner import fingerprint,unit
    from fast import free_memory,InferenceManager
    InferenceManager.get_available_gpu_memory=free_memory
    RUN.mkdir(parents=True,exist_ok=True)
    conf=fingerprint(MODELS)
    manifest=pd.read_csv(ROOT/'temporal.csv').set_index('task')
    code=digest(ROOT/'temporal.py')
    for n in NAMES[a.shard::a.shards]:
        x,y,parts,info=data(n)
        assert info['digest']==manifest.loc[n,'digest']
        for s in SEEDS:
            arms,pilot,test=split(y,parts,s)
            for arm,fit in arms.items():
                path=RUN/f'{n}_{s}_{arm}.npz'
                if path.exists():
                    with np.load(path) as d:
                        assert d['version'].item()==code and d['config'].item()==conf
                        assert d['input'].item()==info['digest']
                    continue
                result=unit(x,y,fit,test,s,MODELS)
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**result,pilot=pilot,ypilot=y[pilot],
                                    version=code,config=conf,input=info['digest'])
                tmp.replace(path)
                print(path.name,flush=True)
if __name__=='__main__': main()
