"""实验 3.2 D14。在验封后构建评分专用原始参照，三态共用同一标量集合。"""

from math import fsum, isfinite

import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import build_features

from utils.io import need, sha
from ..pad_contract import arrays_id
from . import rmfm, rmfm_case, sor_offsets
from .rmfm_case import figure
from .rmfm_counts import LABELS, packed
from .sor_offsets import stats, direction

SCHEMA = "atsr.rmfm.D14.v1"
CONDITIONS = ("C14", "C2", "C6")
H9 = ("J_relative", "B_vector")


def versions():
    return dict(
        bias=sha(__file__),
        case=sha(rmfm_case.__file__),
        stats=sha(sor_offsets.__file__),
    )


def observed(truth):
    xy = truth["reference"]
    return truth["reference_observed"] & np.isfinite(xy).all(-1) & (xy != 0).any(-1)


def reference(truth, ball):
    human = np.where(observed(truth)[..., None], truth["reference"], 0.0)
    # 仅生成 Fclean。不得重建或屏蔽已经封存的 Fpre、Fpost。
    return build_features(human, ball)


def eligible(data, truth, clean):
    mask = data["remaining"] & truth["missing"]
    dep = rmfm.dependencies(mask, data["occupied"])
    available = rmfm.available(observed(truth), data["occupied"], data["ball"])
    need(
        clean.shape == data["pre"].shape == data["post"].shape == (*rmfm.SHAPE, 1)
        and clean.dtype == np.float64,
        "Invalid D14 reference",
    )
    for tensor in (clean, data["pre"], data["post"]):
        available &= np.isfinite(tensor[..., 0])
    return dep & available


def measures(n, before, after):
    need(
        n >= 0
        and all(isfinite(v) and v >= 0 for v in (before, after))
        and (n or not (before or after)),
        "Invalid D14 totals",
    )
    a = before / n if n else None
    b = after / n if n else None
    return dict(
        count=n,
        sum_pre=before,
        sum_post=after,
        mae_pre=a,
        mae_post=b,
        delta=b - a if a is not None and b is not None else None,
        undefined=None if n else "empty_denominator",
    )


def combine(items):
    need(items, "Missing D14 members")
    return measures(
        sum(x["count"] for x in items),
        fsum(x["sum_pre"] for x in items),
        fsum(x["sum_post"] for x in items),
    )


def clip(member, z, truth, data):
    clean = reference(truth, data["ball"])
    valid = eligible(data, truth, clean)
    groups = {}
    for i, name in enumerate(LABELS):
        r, g = divmod(i, 2)
        k = (r, slice(2 * g, 2 * g + 2))
        use = valid[k]
        ref = clean[..., 0][k][use]
        errors = [
            fsum(np.abs(data[side][..., 0][k][use] - ref)) for side in ("pre", "post")
        ]
        groups[name] = measures(int(use.sum()), *errors)
    candidate = None
    if member["condition"] == "C14":
        candidate = rmfm_case.candidate(z, truth, data, clean, valid)
    return dict(
        bias=dict(
            groups=groups,
            eligible_bits=packed(valid),
            artificial_remaining_bits=packed(data["remaining"] & truth["missing"]),
            reference_id=arrays_id({"clean": clean}),
            source_frames=z["source_frames"].tolist(),
            persons=z["persons"].tolist(),
            invalid_clean=np.argwhere(
                rmfm.defined(data["occupied"]) & ~np.isfinite(clean[..., 0])
            ).tolist(),
            candidate=candidate,
        )
    )


def summary(rows):
    need(rows and len({r["draw"] for r in rows}) == len(rows), "Invalid D14 draws")
    if not all(r["ok"] for r in rows):
        return dict(blocked=True, draws=[r["draw"] for r in rows if not r["ok"]])
    groups: dict = {}
    h: dict = {}
    for name in LABELS:
        series = [dict(draw=r["draw"], **r["groups"][name]) for r in rows]
        d = direction(series, lambda r: r["delta"])
        groups[name] = dict(
            unit="rad" if name == "B_angle" else "px",
            count=sum(r["count"] for r in series),
            rounds=len(rows),
            mae_pre=stats(series, lambda r: r["mae_pre"]),
            mae_post=stats(series, lambda r: r["mae_post"]),
            delta=d,
            undefined=None if d["n"] else "empty_denominator",
        )
        if name in H9:
            v = d["mean"]
            trend = (
                "undefined"
                if v is None
                else "lower"
                if v < 0
                else "higher"
                if v > 0
                else "equal"
            )
            h[name] = dict(d, direction=trend)
    h["common_draws"] = sorted(set(h[H9[0]]["draws"]) & set(h[H9[1]]["draws"]))
    return dict(blocked=False, groups=groups, H9=h)


def summarize(rec):
    rec.update(D14={}, H9={}, D14_notes={}, bias_rounds=[])
    for c in CONDITIONS:
        selected = [r for r in rec["rounds"] if r["condition"] == c]
        if not selected:
            rec["D14_notes"][c] = "not_requested"
            continue
        series = []
        for r in sorted(selected, key=lambda x: x["draw"]):
            items = [
                m["bias"]["groups"] for m in rec["members"] if m["group"] == r["group"]
            ]
            need(len(items) == r["clips"] > 0, "Missing D14 member")
            groups = {k: combine([m[k] for m in items]) for k in LABELS}
            for k, g in groups.items():
                need(
                    g["count"] <= r["groups"][k]["dependent"],
                    "D14 exceeds dependent count",
                )
            series.append(
                dict(
                    group=r["group"],
                    condition=c,
                    draw=r["draw"],
                    ok=r["ok"],
                    groups=groups,
                )
            )
        rec["bias_rounds"].extend(series)
        result = summary(series)
        if result["blocked"]:
            rec["H9"][c] = rec["D14"][c] = result
            continue
        rec["H9"][c] = result["H9"]
        if c == "C14" or any(g["count"] for g in result["groups"].values()):
            rec["D14"][c] = result["groups"]
        else:
            rec["D14_notes"][c] = dict(
                reason="no_evaluable_component", groups=result["groups"]
            )
    if rec["D14"].get("C14", {}).get("blocked"):
        rec["figure19b"] = dict(selected=None, reason="blocked")
    else:
        rec["figure19b"] = figure(rec["members"])
