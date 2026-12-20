"""Independent test-set checks against scikit-learn, bypassing the formula path."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from analyze import ROOT, expected, panel
from decisions import RULES
from protocol import MODELS


def main():
    scores=pd.read_csv(ROOT/'results'/'scores.csv',float_precision='round_trip')
    lookup=scores.set_index(['id','seed','arm','model'])
    n=0
    worst=0.
    # One predetermined seed for all studied tasks, arms and learners.
    for task,seed,arm in expected(panel()):
        if seed!=101:
            continue
        with np.load(ROOT/'runs'/'core'/f'{task.id}_{seed}_{arm}.npz') as a:
            tr=a['y_train'].mean()
            y=a['y_test']
            for m in MODELS:
                row=lookup.loc[task.id,seed,arm,m]
                p=a[m+'_test']
                np.testing.assert_allclose(roc_auc_score(y,p),row.auroc,atol=1e-12)
                for rule in (*RULES,'known_prevalence'):
                    pred=p>row['cut_'+rule]
                    if rule=='uniform':
                        pred=np.column_stack([(1-p)/(1-tr),p/tr]).argmax(axis=1)
                    if rule=='batch_mean':
                        pred=np.column_stack([(1-p)*(1-p.mean())/(1-tr),p*p.mean()/tr]).argmax(axis=1)
                    err=abs(f1_score(y,pred,average='macro')-row[rule])
                    if err>1e-12:
                        raise ValueError((task.id,arm,m,rule,err))
                    worst=max(worst,err)
                    n+=1
    result={'seed':101,'n_f1_checks':n,'max_abs_error':worst}
    print(result)
    (ROOT/'results'/'independent_checks.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
