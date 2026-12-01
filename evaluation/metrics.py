import warnings

import numpy as np
from .io import need as require


def percent(num,den):
    return 100.0*int(num)/int(den) if den else None


def measures(y,p):
    require(len(y)==len(p) and np.all((p>=0)&(p<8)),"预测类别超界")
    mat=np.bincount(8*y.astype(np.int64)+p,minlength=64).reshape(8,8)
    support=mat.sum(1)
    present=support>0
    recalls=np.divide(mat.diagonal()*100,support,out=np.full(8,np.nan),where=present)
    return dict(n=len(y),correct=int(mat.trace()),accuracy_pct=percent(mat.trace(),len(y)),
                class_count=int(present.sum()),mpca_pct=float(recalls.mean()) if present.all() else None),mat


def paired(y,p,q):
    a=(p==y);b=(q==y);different=(p!=q)
    good=int(np.count_nonzero(~a&b));bad=int(np.count_nonzero(a&~b))
    both=int((a&b).sum());neither=int((~a&~b).sum());other=int((~a&~b&different).sum())
    changed=int(different.sum());stayed=len(y)-changed
    require(good+bad+both+neither==len(y) and changed==good+bad+other and good-bad==int(b.sum())-int(a.sum()),"配对预测计数未闭合")
    return dict(n=len(y),left_correct=int(a.sum()),right_correct=int(b.sum()),wrong_to_correct=good,correct_to_wrong=bad,
                both_correct=both,both_wrong=neither,wrong_to_different_wrong=other,prediction_changed=changed,
                prediction_unchanged=stayed,net_correct=good-bad,delta_accuracy_pp=percent(good-bad,len(y)),
                left_accuracy_pct=percent(a.sum(),len(y)),right_accuracy_pct=percent(b.sum(),len(y)))
def valid_observations(xy):
    return np.isfinite(xy).all(axis=-1) & np.any(xy != 0., axis=-1)


def norm2(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def reference_scale(clean):
    observed = valid_observations(clean)
    valid = observed[..., [5, 6, 11, 12]].all(axis=-1)
    shoulder = (clean[..., 5, :] + clean[..., 6, :]) * .5
    hip = (clean[..., 11, :] + clean[..., 12, :]) * .5
    lengths = norm2(shoulder - hip)
    valid &= np.isfinite(lengths) & (lengths > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(np.where(valid, lengths, np.nan), axis=1)
