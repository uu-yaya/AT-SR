"""表 59(b) 的输入对照。仅在公开观测上构建，保留原样占位。"""

import numpy as np
from . import sor_blce, sor_candidates, sor_gates, sor_writeback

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
    if method == "w/o SCG":
        return sor_writeback.compute(z, alarm, "O-FB")
    if method == "w/o ITRC":
        rows = sor_candidates.candidate_rows(z, "O0")
        # 只采用相邻帧候选。其余证据、分数和决定从这些候选重新计算。
        frozen = sor_blce.candidate_evidence(dict(z, alarm=alarm), rows)
        evidence = sor_blce.segments(z, alarm, rows)
        status = np.where(
            rows["available"],
            np.where(evidence["used"].any(1), "finite", "no_evidence"),
            "no_candidate",
        )
        scored = dict(
            rows,
            **evidence,
            **sor_blce.reductions(evidence),
            evidence_status=status,
            **{"frozen_" + k: v for k, v in frozen.items()},
        )
        return sor_gates.write(z, scored, "full")
    need(method == "Naive-Rep", "Unknown offset path")
    return sor_stage.compute(z, alarm, "O0")


def with_input_endpoints(x, trace):
    """从同一公开 Xoff 分支。只替换缺口端点坐标来源。"""
    z, y, take = p4.recovery_args(ev.p4_window(x), trace)
    fill = ofmr.recover(z, y, take, "M-A")
    return dict(
        x,
        **{"trace_" + k: v.copy() for k, v in trace.items()},
        **{"fill_" + k: v for k, v in fill.items()},
        **features(x, fill["coordinates"], fill["post_valid"], fill["M_remain"]),
    )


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
    prefix = "all_" if method == "w/o SCG" else ""
    take = rows[prefix + "accepted"]
    xoff = x["xy"].copy()
    if take.any():
        xoff[take] = rows[prefix + "after_offsets"][take]
    fill = ofmr.recover(
        dict(z, raw=x["xy"]),
        xoff,
        take,
        "M-A" if method in ("Miss-Only", "Naive-Rep") else "M-B",
    )
    return dict(
        x,
        alarm=alarm,
        xoff=xoff,
        accepted=take,
        **p4.pack(z, rows),
        **{"fill_" + k: v for k, v in fill.items()},
        **features(x, fill["coordinates"], fill["post_valid"], fill["M_remain"]),
    )
