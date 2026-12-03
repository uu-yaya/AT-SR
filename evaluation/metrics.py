"""Metrics on arrays and per-draw rows, independent of any run directory."""
from collections import defaultdict
import warnings

import numpy as np
from .io import need as require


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


def summarize_draws(rows, fields, metrics):
    """Compute equally weighted mean and range when every draw has the given metric."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    output = []
    for key, draws in groups.items():
        summary = dict(zip(fields, key))
        summary["draws"] = len(draws)
        for metric in metrics:
            values = [draw[metric] for draw in draws]
            complete = all(value is not None for value in values)
            for suffix, aggregate in (("mean", np.mean), ("min", min), ("max", max)):
                summary[f"{metric}_{suffix}"] = float(aggregate(values)) if complete else None
        output.append(summary)
    return output


def distribution(values):
    """Summarize finite point errors and count the unavailable measurements."""
    data = np.asarray(values)
    finite = data[np.isfinite(data)]
    summary = dict(n=len(data), scored=len(finite), unscored=len(data) - len(finite),
                   mean=None, median=None, p90=None, p95=None)
    if finite.size:
        median, p90, p95 = np.percentile(finite, [50, 90, 95])
        summary.update(mean=float(finite.mean()), median=float(median), p90=float(p90), p95=float(p95))
    return summary


def percentile_interval(values):
    """Return the 2.5th and 97.5th percentiles of at least two resampled estimates."""
    if len(values) < 2:
        return None, None
    return tuple(map(float, np.quantile(values, [0.025, 0.975])))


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
