"""原始观测的中心域与计划，使用窗口帧、原槽位、关节三个轴。"""

import numpy as np

from utils.readers.anatomy import torso_scales


def offset_plan(centers, eligible):
    e = int(eligible.sum())
    n = (e + 10) // 20
    reason = None
    if not e:
        reason = "scale_excluded" if centers.any() else "no_observed_center"
    elif not n:
        reason = "below_half"
    return dict(e=e, N=n, zero_reason=reason)


def population(xy, valid, names):
    scale, measured = torso_scales(xy, valid, names)
    slots = valid.any(axis=(0, 2))
    bins = np.select([~slots, scale <= 0, scale < 5], [-1, 0, 1], default=2)
    h = np.zeros_like(valid)
    h[2:-2] = valid[2:-2]
    t = np.zeros_like(valid)
    t[2:-2] = h[2:-2] & valid[1:-3] & valid[3:-1]
    estimate = t & (bins[None, :, None] > 0)
    eligible = h & (bins[None, :, None] == 2)
    return dict(
        scale=scale,
        measured=measured,
        bins=bins,
        H=h,
        T=t,
        estimate=estimate,
        E=eligible,
    )


def detail_arrays(xy, valid, names):
    xy = np.asarray(xy, dtype=np.float64)
    p = population(xy, valid, names)
    t, m, j = np.nonzero(p["estimate"])
    d = np.zeros(valid.shape, dtype=np.float64)
    delta = xy[t, m, j] - (xy[t - 1, m, j] * 0.5 + xy[t + 1, m, j] * 0.5)
    d[t, m, j] = np.hypot(*delta.T) / p["scale"][m]
    pairs = valid[1:] & valid[:-1]
    px = np.zeros(pairs.shape)
    delta = xy[1:][pairs] - xy[:-1][pairs]
    px[pairs] = np.hypot(*delta.T)
    if not np.isfinite(d).all() or not np.isfinite(px).all():
        raise ValueError("Non-finite displacement or deviation")
    return dict(**p, observed=valid, D=d, pairs=pairs, px=px)
