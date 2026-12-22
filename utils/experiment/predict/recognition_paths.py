"""表 59(b) 的输入对照。仅在公开观测上构建，保留原样占位。"""

import numpy as np

from utils.io import need
from .. import recognition_evidence as ev, ofmr_contract as p4
from ..scoring.rmfm import dependencies
from . import pad_trace, sor, sor_stage, ofmr, rmfm


def features(x, xy, valid, missing):
    f = rmfm.features(xy, valid, missing, x["occupied"], x["ball"][10:30])
    return dict(
        pre=f["pre"],
        post=f["post"],
        dependencies=dependencies(missing, x["occupied"]),
        features=f["post"].astype(np.float32),
    )


def offsets(z, alarm, method):
    if method == "Miss-Only":
        return dict(accepted=np.zeros_like(alarm))
    need(method == "Naive-Rep", "Unknown offset path")
    return sor_stage.compute(z, alarm, "O0")


def build(method, x):
    if method == "Mask-Only":
        missing = x["occupied"][None, :, None] & ~x["observed"]
        return dict(x, **features(x, x["xy"], x["observed"], missing))
    root = ev.p4_window(x)
    z = pad_trace.trace(
        p4.measured(root), observed=x["observed"], occupied=x["occupied"]
    )
    ev.check_pad(z)
    alarm = sor.full_alarm(z)
    rows = offsets(z, alarm, method)
    take = rows["accepted"]
    xoff = x["xy"].copy()
    if take.any():
        xoff[take] = rows["after_offsets"][take]
    fill = ofmr.recover(dict(z, raw=x["xy"]), xoff, take, "M-A")
    return dict(
        x,
        alarm=alarm,
        xoff=xoff,
        accepted=take,
        **p4.pack(z, rows),
        **{"fill_" + k: v for k, v in fill.items()},
        **features(x, fill["coordinates"], fill["post_valid"], fill["M_remain"]),
    )
