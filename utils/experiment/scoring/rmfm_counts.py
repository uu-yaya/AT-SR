"""D13(b) 的计数与表 57。独立按标量检查结构、依赖、有效性与变化。"""

from base64 import b64encode
import numpy as np
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph

from utils.io import need
from . import rmfm
from .sor_offsets import stats

STREAMS = "JVBM"
LABELS = ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")
COUNTS = (
    "defined",
    "dependent",
    "changed",
    "invalid_before",
    "invalid_after",
    "invalid_union",
)


def packed(mask):
    return b64encode(np.packbits(mask, bitorder="little").tobytes()).decode("ascii")


def finite_identity(d):
    """从封存 J 的绝对位置逐项核对图关系与时序关系，不调用构建或屏蔽入口。"""
    x = d["xrep"]
    used = d["valid"]
    human = d["human"]
    converted = ~used & np.isfinite(x).all(-1) & (x != 0).any(-1)
    need(
        d["converted"].dtype == bool
        and np.array_equal(converted, d["converted"])
        and human.dtype == np.float64
        and np.array_equal(human, np.where(used[..., None], x, 0.0))
        and np.isfinite(human).all()
        and np.isfinite(d["ball"]).all(),
        "Wrong model coordinates",
    )
    j, v, b, m = d["pre"][..., 0]
    pos = j[:2]
    graph = volleyball_graph()
    actual = pos.transpose(1, 2, 0).reshape(20, 12, 18, 2)
    need(
        np.array_equal(actual[:, :, :17], human)
        and np.all(actual[:, :, 17] == d["ball"][:, None]),
        "Wrong J input or ball order",
    )
    need(
        np.array_equal(j[2:], pos - pos[:, :, graph.center])
        and np.array_equal(b[:2], pos - pos[:, :, graph.connect_joint]),
        "Wrong center or parent",
    )
    length = np.sqrt(b[0] ** 2 + b[1] ** 2) + 1e-4
    need(np.array_equal(b[2:], np.arccos(b[:2] / length)), "Wrong bone angle")
    for base, motion in ((pos, v), (b[:2], m)):
        for step, start in ((1, 0), (2, 2)):
            need(
                np.array_equal(
                    motion[start : start + 2, :18],
                    base[:, step : 18 + step] - base[:, :18],
                ),
                "Wrong motion endpoints",
            )


def inspect(d):
    p, q = d["pre"], d["post"]
    occupied = d["occupied"]
    r = rmfm.audit(p, q, d["remaining"], occupied)
    scope = rmfm.defined(occupied)
    dep = rmfm.dependencies(d["remaining"], occupied)
    bad_p = scope & ~np.isfinite(p[..., 0])
    bad_q = scope & ~np.isfinite(q[..., 0])
    union = bad_p | bad_q
    r["nonfinite"] = dict(
        pre=np.argwhere(bad_p).tolist(),
        post=np.argwhere(bad_q).tolist(),
        union=np.argwhere(union).tolist(),
    )
    for name, mask in (
        ("invalid_before", bad_p),
        ("invalid_after", bad_q),
        ("invalid_union", union),
    ):
        r[name] = mask.reshape(4, 2, -1).sum(-1).tolist()
    r["table57_ok"] = all(
        not (x["unavailable"] or x["violations"]) for x in r["checks"].values()
    )
    r["ok"] = r["ok"] and not union.any()
    r["converted"] = np.argwhere(d["converted"]).tolist()
    r["dependent_bits"] = packed(dep)
    r["remaining_bits"] = packed(d["remaining"])
    r["occupied"] = occupied.tolist()
    if not union.any():
        finite_identity(d)
    for mask, dependent, changed in zip(
        r["defined"], r["dependent"], r["changed"], strict=True
    ):
        need(
            all(
                0 <= c <= b <= a
                for a, b, c in zip(mask, dependent, changed, strict=True)
            ),
            "D13(b) scalar count mismatch",
        )
    return r


def aggregate(items):
    need(items, "Missing feature members")
    sums = {
        k: np.asarray([r[k] for r in items]).sum(axis=0).reshape(-1).tolist()
        for k in COUNTS
    }
    result: dict = {}
    for i, name in enumerate(LABELS):
        result[name] = {k: sums[k][i] for k in COUNTS}
    for i, stream in enumerate(STREAMS):
        result[stream] = {k: sum(sums[k][2 * i : 2 * i + 2]) for k in COUNTS}
    for group in result.values():
        need(
            0 <= group["changed"] <= group["dependent"] <= group["defined"],
            "Invalid D13(b) totals",
        )
        group["ratio"] = (
            group["dependent"] / group["defined"] if group["defined"] else None
        )
        group["undefined"] = "no_defined_component" if group["defined"] == 0 else None
    return result


def summary(rounds):
    return {
        name: dict(
            {k: sum(r["groups"][name][k] for r in rounds) for k in COUNTS},
            ratio=stats(rounds, lambda r: r["groups"][name]["ratio"]),
        )
        for name in (*LABELS, *STREAMS)
    }


def table57(items):
    return {
        name: {
            k: sum(r["checks"][name][k] for r in items)
            for k in ("total", "violations", "unavailable")
        }
        for name in ("independent", "angle", "pixel")
    }
