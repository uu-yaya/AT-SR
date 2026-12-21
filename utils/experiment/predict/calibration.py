"""只对可判定样本取分位数，峰值筛选不更改原始分数。"""

import numpy as np
from utils.io import need


def alarms(score, peak, cutoff):
    return peak & (score > cutoff)


def calibrate(score, can, peak, alpha, *, filtered=True, witness=False):
    need(
        score.shape == can.shape == peak.shape
        and can.dtype == peak.dtype == bool
        and not (peak & ~can).any(),
        "Invalid calibration masks",
    )
    values = score[can].astype(np.float64)
    flags = peak[can]
    need(
        np.isfinite(values).all() and (values >= 0).all() and 0 < alpha < 1,
        "Invalid calibration values",
    )
    samples = np.where(flags, values, 0.0) if filtered else values
    count = int(samples.size)
    threshold = (
        float(np.quantile(samples, 1 - alpha, method="linear")) if count else None
    )
    n = int(np.count_nonzero(samples > threshold)) if count else 0
    # 关节参照的复核依据。独立查找原顺序统计量，不向预测参数文件传递样本。
    interpolation = None
    if count and witness:
        h = (count - 1) * (1 - alpha)
        lower, upper = int(h), int(np.ceil(h))
        ordered = np.partition(samples, [lower, upper])
        interpolation = dict(
            index=h, lower=float(ordered[lower]), upper=float(ordered[upper])
        )
    return dict(
        interpolation=interpolation,
        alpha=alpha,
        threshold=threshold,
        included=count,
        excluded=can.size - count,
        peaks=int(flags.sum()),
        zeros=int((values == 0).sum()),
        sample_zeros=int((samples == 0).sum()),
        alarms=n,
        rate=n / count if count else None,
    )


def thresholds(score, can, peak, profile):
    need(
        score.ndim == 2 and score.shape[1] == len(profile["joints"]), "Wrong score axes"
    )
    common = [calibrate(score, can, peak, a) for a in profile["global_alpha"]]
    by_joint = [
        dict(
            joint=j,
            name=name,
            **calibrate(
                score[:, j], can[:, j], peak[:, j], profile["joint_alpha"], witness=True
            ),
        )
        for j, name in enumerate(profile["joints"])
    ]
    return common, by_joint


def documented_interpolation(row, profile, reference):
    """只接受已登记的参照算式，逐值复现两端插值。不能由差值大小推断。"""
    w = row["interpolation"]
    if (
        w is None
        or profile.get("reference_interpolation") != "lower+fraction*(upper-lower)"
    ):
        return False
    h = (row["included"] - 1) * (1 - row["alpha"])
    f = h - int(h)
    a, b = w["lower"], w["upper"]
    return (
        h == w["index"]
        and f >= 0.5
        and a <= b
        and a + (b - a) * f == reference
        and b - (b - a) * (1 - f) == row["threshold"]
    )


def reference_check(common, joints, profile, scope, g, j):
    """真实差异按项暂停。合成输出仅在本夹具内复用，不能批准真实阈值。"""
    expected = profile["joints"]
    need(
        [v["alpha"] for v in common] == profile["global_alpha"]
        and [v["joint"] for v in joints] == list(range(len(expected)))
        and [v["name"] for v in joints] == expected
        and len(j) == len(expected)
        and all(r["alpha"] == profile["joint_alpha"] for r in joints),
        "Calibration order differs",
    )
    (global_row,) = [r for r in common if r["alpha"] == profile["joint_alpha"]]
    diff = [i for i, x in enumerate(joints) if x["threshold"] != j[i]]
    synthetic = scope == "synthetic-Verify"
    explained = [i for i in diff if documented_interpolation(joints[i], profile, j[i])]

    def valid(row):
        return (
            row["included"] > 0
            and row["threshold"] is not None
            and np.isfinite(row["threshold"])
        )

    g_ok = all(valid(r) for r in common) and (synthetic or global_row["threshold"] == g)
    j_ok = all(valid(r) for r in joints) and (synthetic or diff == explained)

    def status(ok):
        return ("fixture_only" if synthetic else "verified") if ok else "blocked"

    return dict(
        G=status(g_ok),
        J=status(j_ok),
        global_reference=g,
        global_match=global_row["threshold"] == g,
        joint_reference=list(j),
        joint_mismatch=diff,
        explained_joints=explained,
        empty_joints=[v["joint"] for v in joints if not v["included"]],
    )
