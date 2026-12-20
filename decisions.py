"""Decision procedures. Test labels are intentionally absent from the policy API."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

TARGETS = (.01, .02, .05, .10, .20, .35, .50)
RULES = ('default', 'uniform', 'holdout', 'oof', 'youden', 'fidelity',
         'batch_mean', 'switch', 'transport')


def rates(y, p, cut):
    pred = p > cut
    return pred[y == 1].mean(), pred[y == 0].mean()


def macro(t, f, pi):
    """Macro-F1 from true/false positive rates and evaluation prevalence."""
    tp, fp = pi*t, (1-pi)*f
    return tp/(pi+tp+fp) + (1-pi-fp)/(2-pi-tp-fp)


def partitions(y, p):
    """One midpoint between each consecutive pair, never split tied predictions."""
    levels, inv = np.unique(p, return_inverse=True)
    # Include all-positive and all-negative using the probability support [0,1].
    cuts = np.r_[np.nextafter(0., -1.), (levels[1:]+levels[:-1])/2, 1.]
    tp = np.r_[y.sum(), y.sum()-np.cumsum(np.bincount(inv, weights=y))]
    tn = np.r_[0., np.cumsum(np.bincount(inv, weights=1-y))]
    return cuts, tp/y.sum(), 1-tn/(len(y)-y.sum())


def best(table, pi):
    cuts,t,f = table
    obj = t-f if pi is None else macro(t,f,pi)
    tied = np.flatnonzero(obj >= obj.max()-1e-12)
    return float(cuts[tied[np.argmin(abs(cuts[tied]-.5))]])


def prior_cut(train, target):
    return train*(1-target) / (train*(1-target)+(1-train)*target)


def corrected(p, train, target=.5):
    a = p*target/train
    b = (1-p)*(1-target)/(1-train)
    return a/(a+b)


def decide(y, oof, fold, query):
    train = y.mean()
    pos,neg = oof[y==1].mean(),oof[y==0].mean()
    avg = float(query.mean())
    gap = pos-neg
    estimated = np.clip((avg-neg)/gap, .01, .99) if gap > .01 else train
    fidelity = (oof>.5).mean()/train
    hold = fold==0
    table = partitions(y,oof)
    def projected(c):
        return macro(*rates(y,oof,c), estimated)
    forecast = projected(train)-projected(.5)
    cuts = dict(default=.5, uniform=train,
                holdout=best(partitions(y[hold],oof[hold]), y[hold].mean()),
                oof=best(table,train), youden=best(table,None),
                fidelity=train if fidelity<.34 else .5,
                batch_mean=prior_cut(train,avg),
                switch=train if forecast>0 else .5, transport=best(table,estimated))
    diag = dict(oof_gap=gap, estimate=estimated, soft_mean=avg, hard_rate=(query>.5).mean(),
                fidelity_ratio=fidelity, forecast=forecast, fallback=int(gap<=.01))
    return cuts,diag


def evaluate(y, oof, fold, query, truth):
    cuts, record = decide(y,oof,fold,query)
    train, actual = y.mean(), truth.mean()
    # Deliberately separate the oracle from deployable decision rules.
    cuts['known_prevalence'] = best(partitions(y,oof),actual)
    record.update(train_rate=train, test_rate=actual, n_train=len(y), n_test=len(truth),
                  n_val=int(sum(fold==0)), val_pos=int(y[fold==0].sum()),
                  auroc=roc_auc_score(truth,query), ap=average_precision_score(truth,query))
    for rule,c in cuts.items():
        t,f = rates(truth,query,c)
        record[rule] = macro(t,f,actual)
        record['cut_'+rule] = c
        record['tpr_'+rule], record['fpr_'+rule] = t,f
        record['ba_'+rule] = (1+t-f)/2
    for name,p in [('raw',query), ('balanced',corrected(query,train))]:
        record['brier_'+name] = np.mean((p-truth)**2)
        record['nll_'+name] = -np.log(np.clip(np.where(truth==1,p,1-p),1e-12,1)).mean()
    return record
