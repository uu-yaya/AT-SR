"""表 62(b) 的 w/o RMFM。只从同一对封存重放精度转换，不加载模型。"""

import numpy as np

from utils.io import need, sha
from ..inputs.manifests import content
from ..pad_contract import ROOT
from . import rmfm

SCHEMA = "atsr.p6.rmfm.v1"
CONDITIONS = ("C14",)


def versions():
    return dict(
        handoff=sha(__file__), conversion=sha(ROOT / "atsr/recognizers/mpgcn.py")
    )


def compare(pre, post):
    x, y = pre[..., 0], post[..., 0]
    a, b = np.isfinite(x), np.isfinite(y)
    # 先完成目标精度的舍入。比较已存数值，避免减法或阈值另一次单精度舍入。
    delta = np.zeros_like(x, dtype=np.float64)
    with np.errstate(over="ignore"):
        np.subtract(x, y, out=delta, where=a & b, dtype=np.float64)
    changed = np.abs(delta) > rmfm.TOL
    return dict(
        pre=content(pre),
        post=content(post),
        pre_invalid=np.argwhere(~a).tolist(),
        post_invalid=np.argwhere(~b).tolist(),
        changed=np.argwhere(changed).tolist(),
    ), changed


def precision(pre, post):
    need(
        pre.shape == post.shape == (*rmfm.SHAPE, 1)
        and pre.dtype == post.dtype == np.float64,
        "Expected sealed double features",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        x, y = pre.astype(np.float32), post.astype(np.float32)
    wide, before = compare(pre, post)
    single, after = compare(x, y)
    crossings = []
    for index in np.argwhere(before ^ after).tolist():
        loc = (*index, 0)
        values = [
            float(a[loc]) if np.isfinite(a[loc]) else None for a in (pre, post, x, y)
        ]
        crossings.append(
            dict(
                index=index,
                pre64=values[0],
                post64=values[1],
                pre32=values[2],
                post32=values[3],
            )
        )
    ok = not any(v["pre_invalid"] or v["post_invalid"] for v in (wide, single))
    return dict(
        float64=wide,
        float32=single,
        ok=ok,
        crossings=crossings,
        only_float64=np.argwhere(before & ~after).tolist(),
        only_float32=np.argwhere(after & ~before).tolist(),
    )


def clip(m, z, truth, data):
    report = precision(data["pre"], data["post"])
    report.update(
        file=m["token"] + ".npz",
        persons=z["persons"].tolist(),
        source_frames=z["source_frames"].tolist(),
        public={
            k: content(data[k])
            for k in ("xrep", "valid", "remaining", "occupied", "ball")
        },
    )
    return dict(p6=report)


def clips(items):
    need(
        len({m["token"] for m in items}) == len(items) > 0,
        "Missing or duplicate P6 feature pair",
    )

    def affected(name):
        return {m["token"] for m in items if m["p6"][name]["changed"]}

    wide = affected("float64")
    single = affected("float32")
    bad = sorted(m["token"] for m in items if not m["p6"]["ok"] or not m["audit"]["ok"])
    return dict(
        ok=not bad,
        clips=len(items),
        faults=bad,
        float64=sorted(wide),
        float32=sorted(single),
        only_float64=sorted(wide - single),
        only_float32=sorted(single - wide),
        local_count=None if bad else len(single),
        local_tokens=None if bad else sorted(single),
    )


def summarize(rec):
    rounds = []
    for g in rec["rounds"]:
        if g["condition"] not in CONDITIONS:
            continue
        items = [m for m in rec["members"] if m["group"] == g["group"]]
        need(
            len(items) == g["clips"] == len({(m["video"], m["anchor"]) for m in items}),
            "Incomplete C14 handoff",
        )
        rounds.append(
            dict(
                condition=g["condition"],
                draw=g["draw"],
                group=g["group"],
                **clips(items),
            )
        )
    need(rounds, "P6 requires C14")
    rec["p6"] = dict(
        ablation="w/o RMFM",
        baseline="pre",
        full="post",
        model_input="not_run",
        conversion="astype(float32)",
        tolerance=rmfm.TOL,
        rounds=rounds,
    )
    need(all(r["ok"] for r in rounds), "C14 precision or Table 57 failure")
