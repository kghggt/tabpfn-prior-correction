"""Pinned OpenML IDs. Download only the original tables and metadata, never model results."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'/'openml'
DEV = [37,31,1464,1480,1510,44,1494,1489,1067,1068,40983,40981,
       38,310,1056,1050,1049,1065,1071,1467,1487,3,15,25,50,59,333,
       1462,1479,1506,6332,40701,40704,40705,41146,1461,179]
EXTERNAL = [24,43,49,56,151,311,337,451,466,470,717,720,722,724,725,
            727,728,734,737,750,752,770,807,821,826,831,846,847,871,886,
            897,901,915,923,930,934,940,953,958,959,962,970,977,979,980,
            983,990,991,994,997,1004,1010,1011,1019,1021,1046,1120,1460,
            1471,1496,1498,1504,1507,1511,1524,4135,4534,23381,40702,
            40900,40999,41156,42178,42477,43893,43979]
# Closely related sources are pooled, never separated for model selection.
GROUPS = {'nasa':[1049,1050,1056,1065,1067,1068,1071],
          'housing':[821,43979], 'college':[897,930], 'norm':[1496,1507]}
def source(did):
    return next((k for k,v in GROUPS.items() if did in v), str(did))

def read_url(url, path):
    if path.exists():
        return
    for attempt in range(3):
        try:
            r=requests.get(url,timeout=(8,35))
            r.raise_for_status()
            if path.suffix=='.json':
                assert int(r.json()['data_set_description']['id'])==int(path.stem)
            elif not (r.content.startswith(b'PAR1') and r.content.endswith(b'PAR1')):
                raise ValueError('invalid parquet')
            tmp=path.with_suffix('.part')
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return
        except Exception:
            if attempt==2 or ('r' in locals() and r.status_code==404):
                raise
            time.sleep(1+attempt)

def fetch(did):
    meta=CACHE/f'{did}.json'
    data=CACHE/f'{did}.pq'
    try:
        read_url(f'https://www.openml.org/api/v1/json/data/{did}',meta)
        info=json.loads(meta.read_text())['data_set_description']
        url=f'https://data.openml.org/datasets/{did//10000:04d}/{did:04d}/dataset_{did}.pq'
        read_url(url,data)
        return (did,info['name'],hashlib.sha256(data.read_bytes()).hexdigest())
    except Exception as e:
        return (did,'UNAVAILABLE',str(e))

if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for result in pool.map(fetch,DEV+EXTERNAL):
            print(*result,flush=True)
