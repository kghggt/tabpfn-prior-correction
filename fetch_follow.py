"""Download only the inputs included in the frozen follow-up experiment."""
from concurrent.futures import ThreadPoolExecutor
from follow import sample
from fetch import CACHE,fetch

if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    rows=sample()
    with ThreadPoolExecutor(4) as pool:
        for row,(i,n,h) in zip(rows.itertuples(),pool.map(fetch,rows.id)):
            if n=='UNAVAILABLE' or row.sha256!=h: raise RuntimeError((i,n,h))
            print(i,n,h)
