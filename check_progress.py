from analyze import panel, expected, ROOT

def status():
    df=panel()
    for name in ['dev','external']:
        jobs=list(expected(df[df.panel==name]))
        missing=[(r.id,seed,arm) for r,seed,arm in jobs
                 if not (ROOT/'runs'/'core'/f'{r.id}_{seed}_{arm}.npz').exists()]
        print(name,len(jobs)-len(missing),'/',len(jobs),'cells',len(missing),'missing')
        if missing:
            print('unfinished IDs',sorted({x[0] for x in missing}))

if __name__=='__main__':
    status()
