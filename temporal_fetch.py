"""Public archives for the calendar-split study. Read members in place."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
from hashlib import sha256
import requests
BASE=Path(__file__).resolve().parent/'cache'/'temporal'
SOURCES={'bike':'275/bike+sharing+dataset','seoul':'560/seoul+bike+sharing+demand',
        'energy':'374/appliances+energy+prediction','occupancy':'357/occupancy+detection',
        'beijing':'501/beijing+multi+site+air+quality+data',
        'bank':'222/bank+marketing','metro':'492/metro+interstate+traffic+volume',
        'air':'360/air+quality','parking':'482/parking+birmingham','gas':'224/gas+sensor+array+drift+dataset'}
def fetch(name):
    url='https://archive.ics.uci.edu/static/public/'+SOURCES[name]+'.zip'
    path=BASE/(name+'.zip')
    if not path.exists():
        r=requests.get(url,timeout=(10,65))
        r.raise_for_status()
        tmp=path.with_suffix('.part')
        tmp.write_bytes(r.content)
        with ZipFile(tmp) as z:
            assert not z.testzip()
        tmp.replace(path)
    print(name,sha256(path.read_bytes()).hexdigest(),ZipFile(path).namelist()[:6],flush=True)
if __name__=='__main__':
    BASE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(5) as pool:
        tasks={n:pool.submit(fetch,n) for n in SOURCES}
        for n,t in tasks.items():
            try: t.result()
            except Exception as ex: print(n,ex,flush=True)
