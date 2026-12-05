"""Metrics on arrays and per-draw rows, independent of any run directory."""

import numpy as np
from utils.io import need as require


def percent(num,den):
    return 100.0*int(num)/int(den) if den else None


def measures(y, p, *, num_classes=8):
    """Return Top-1, mean per-class accuracy and the true-by-predicted confusion matrix."""
    labels = np.asarray(y)
    predictions = np.asarray(p)
    require(isinstance(num_classes, (int, np.integer)) and num_classes > 0, "类别数量须为正整数")
    require(labels.ndim == 1 and predictions.shape == labels.shape, "标签与预测须逐样本对应")
    for values in (labels, predictions):
        require(not values.size or (values.dtype.kind in "iu" and
                np.all((values >= 0) & (values < num_classes))), "类别编号须在有效范围内")
    codes = num_classes * labels.astype(np.int64) + predictions.astype(np.int64)
    matrix = np.bincount(codes, minlength=num_classes**2).reshape(num_classes, num_classes)
    support = matrix.sum(axis=1)
    present = support > 0
    correct = int(matrix.trace())
    per_class = np.divide(matrix.diagonal() * 100, support, out=np.full(num_classes, np.nan), where=present)
    return dict(n=len(labels), correct=correct, accuracy_pct=percent(correct, len(labels)),
                class_count=int(present.sum()), mpca_pct=float(per_class.mean()) if present.all() else None), matrix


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
