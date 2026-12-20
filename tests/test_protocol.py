import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from protocol import outer, encode, folds, SEEDS
from decisions import best, partitions, corrected, prior_cut, macro, rates, decide, evaluate
from inference import holm, contrasts
from analyze import panel, expected


class ProtocolTests(unittest.TestCase):
    def test_training_only(self):
        x = pd.DataFrame({'a':[1.,np.nan,3.,9999.], 'b':['u','v','u','z']})
        u,v = encode(x,[0,1,2],[3])
        self.assertEqual(u.shape,(3,3))
        np.testing.assert_array_equal(v[0,1:],[0,0])
        x.loc[3] = [-9999.,'u']
        np.testing.assert_array_equal(u,encode(x,[0,1,2],[3])[0])

    def test_no_overlap(self):
        y=np.r_[np.ones(500,int),np.zeros(1500,int)]
        for seed in SEEDS:
            arms,te=outer(y,seed)
            self.assertEqual(len(arms['five']),len(arms['natural']))
            self.assertEqual(y[arms['five']].mean(),.05)
            self.assertAlmostEqual(y[arms['natural']].mean(),.25,places=2)
            for tr in arms.values():
                self.assertFalse(set(tr)&set(te))
                self.assertEqual(len(tr),len(set(tr)))
                seen=[]
                for fit,val in folds(y[tr],seed):
                    self.assertFalse(set(fit)&set(val))
                    self.assertLessEqual(abs(len(val)-len(tr)*.2),1)
                    self.assertGreater(len(fit),len(val))
                    seen.extend(val)
                self.assertEqual(sorted(seen),list(range(len(tr))))

    def test_rare(self):
        arms,_=outer(np.r_[np.ones(60,int),np.zeros(940,int)],12)
        self.assertEqual(list(arms),['natural'])

    def test_panel_integrity(self):
        df=panel()
        self.assertFalse(set(df[df.panel=='dev'].source)&set(df[df.panel=='external'].source))
        self.assertEqual(len(set(df.sha256)),len(df))
        self.assertEqual(len(list(expected(df))),920)

    def test_calibration_and_ranking(self):
        rng=np.random.default_rng(101)
        p=rng.uniform(size=500)
        y=rng.integers(0,2,len(p))
        for train in [.02,.05,.3]:
            for target in [.03,.1,.5,.6]:
                adj=corrected(p,train,target)
                self.assertAlmostEqual(roc_auc_score(y,p),roc_auc_score(y,adj))
                np.testing.assert_array_equal(adj>.5,p>prior_cut(train,target))
            np.testing.assert_allclose(corrected(p,train,train),p)
            self.assertAlmostEqual(prior_cut(train,.5),train)

    def test_partitions_bruteforce(self):
        rng=np.random.default_rng(1220)
        for _ in range(15):
            y=rng.integers(0,2,61)
            p=np.round(rng.uniform(size=len(y)),1)
            cuts,t,f=partitions(y,p)
            expected=[f1_score(y,p>c,average='macro') for c in cuts]
            np.testing.assert_allclose(macro(t,f,y.mean()),expected)
            self.assertAlmostEqual(max(expected),f1_score(y,p>best((cuts,t,f),y.mean()),average='macro'))
            for c in cuts:
                w=np.where(y==1,.05/y.mean(),.95/(1-y.mean()))
                self.assertAlmostEqual(f1_score(y,p>c,sample_weight=w,average='macro'),
                                       macro(*rates(y,p,c),.05))

    def test_no_label_access(self):
        y=np.tile([0,0,0,1],25)
        p=np.linspace(.01,.4,len(y))
        fold=np.arange(len(y))%5
        a=evaluate(y,p,fold,p,y)
        b=evaluate(y,p,fold,p,1-y)
        for k in a:
            if k.startswith('cut_') and k!='cut_known_prevalence':
                self.assertEqual(a[k],b[k])
        cuts,_=decide(y,p,fold,p)
        changed,_=decide(y,p,fold,p+.4)
        for k in ('default','uniform','holdout','oof','youden','fidelity'):
            self.assertEqual(cuts[k],changed[k])

    def test_degenerate_scores(self):
        y=np.tile([0,1],50)
        p=np.full(len(y),.1)
        cuts,d=decide(y,p,np.arange(len(y))%5,p)
        self.assertEqual(d['fallback'],1)
        self.assertEqual(d['hard_rate'],0)
        self.assertAlmostEqual(d['soft_mean'],.1)
        self.assertEqual(cuts['transport'],cuts['oof'])

    def test_holm(self):
        np.testing.assert_allclose(holm([.02,.002,.04,.6]),[.06,.008,.08,.6])

    def test_interaction(self):
        rows=[]
        for m in ['icl','pfn','lr','lgb']:
            for arm in ['natural','five']:
                g=int(arm=='five')
                rows.append(dict(model=m,arm=arm,source='a',id=123,paired=True,panel='external',
                                 uniform=.45+g*(.3 if m in ['icl','pfn'] else .2),
                                 oof=.5,default=.4,transport=.6))
        data=pd.DataFrame(rows)
        np.testing.assert_allclose(contrasts(data).values,[[.35,.25,-.05,.3,.1,.1]])
        np.testing.assert_allclose(contrasts(pd.concat([data]*4)),contrasts(data))


if __name__=='__main__':
    unittest.main()
