"""Hardware audit, independent stock estimators vs the saved pilot predictions."""
import json

import numpy as np
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier

from decisions import corrected
from protocol import ROOT, encode, load
from runner import WEIGHTS, CHECKPOINT


def main():
    records=[]
    for did in [37,31]:
        x,y,_=load(did)
        for arm in ('natural','five'):
            path=ROOT/'runs'/'core'/f'{did}_101_{arm}.npz'
            data=dict(np.load(path,allow_pickle=False))
            ix=data['train_idx']
            a,b=encode(x,ix,data['test_idx'])
            cfg=dict(random_state=101,n_estimators=4,device='cuda')
            pfn=TabPFNClassifier(**cfg,model_path=WEIGHTS/CHECKPOINT['pfn'][0])
            icl=TabICLClassifier(**cfg,model_path=WEIGHTS/CHECKPOINT['icl'][0],
                                 n_jobs=1,allow_auto_download=False)
            for m,obj in [('pfn',pfn),('icl',icl)]:
                obj.fit(a,y[ix])
                fresh=obj.predict_proba(b)[:,1].astype(float)
                stored=data[m+'_test']
                diff=max(abs(fresh-stored))
                records.append(dict(id=did,arm=arm,check=m+'_stock',
                                    max_abs_error=diff,changed=int(sum((fresh>.5)!=(stored>.5)))))
                np.testing.assert_allclose(fresh,stored,atol=1e-5,rtol=0)
            pfn.set_params(balance_probabilities=True)
            official=pfn.predict_proba(b)[:,1].astype(float)
            adj=corrected(data['pfn_test'],y[ix].mean())
            records.append(dict(id=did,arm=arm,check='balance_probabilities',
                                max_abs_error=max(abs(official-adj)),
                                changed=int(sum((official>.5)!=(adj>.5)))))
            np.testing.assert_allclose(official,adj,atol=1e-5,rtol=0)
    (ROOT/'results'/'model_checks.json').write_text(json.dumps(records,indent=2)+'\n')
    print(max(r['max_abs_error'] for r in records),sum(r['changed'] for r in records))


if __name__=='__main__':
    main()
