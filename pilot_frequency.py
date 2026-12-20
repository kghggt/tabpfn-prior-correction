"""Exact pilot probabilities for the fallback audit, with equal fit weights."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from scipy.stats import binom
from protocol import ROOT
from decisions import TARGETS


def probabilities(cases, fits):
    key = ['id','seed','model']
    assert len(fits) == 180 and not fits.duplicated(key).any()
    assert not cases.duplicated(key+['x']).any() and cases.x.between(0,100).all()
    counts = cases.groupby(key).size()
    expected = fits.set_index(key).grid
    pd.testing.assert_series_equal(counts.sort_index(), expected[expected>0].sort_index(),
                                   check_names=False)
    assert np.array_equal(cases.endpoint != cases.cut, cases.changed)
    assert np.array_equal(cases.gain > cases.slack+1e-10, cases.strict_gain)
    assert (cases.changed == cases.strict_gain).all()
    freq = cases.groupby('x').agg(fallback=('changed','size'), change=('changed','sum'))
    freq = freq.reindex(range(101),fill_value=0) / len(fits)
    weights = binom.pmf(np.arange(101),100,np.asarray(TARGETS)[:,None])
    np.testing.assert_allclose(weights.sum(1),1)
    out = pd.DataFrame(weights @ freq.to_numpy(), columns=freq.columns)
    out.insert(0,'p',TARGETS)
    return out


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    res=ROOT/'results'
    cases=pd.read_csv(res/'fallback.csv',float_precision='round_trip')
    out=probabilities(cases,pd.read_csv(res/'prior_cells.csv'))
    path=res/'pilot_frequency.csv'
    if ap.parse_args().verify:
        pd.testing.assert_frame_equal(pd.read_csv(path),out,rtol=1e-12,atol=0)
    else:
        out.to_csv(path,index=False)
    print(out.to_string(index=False))
