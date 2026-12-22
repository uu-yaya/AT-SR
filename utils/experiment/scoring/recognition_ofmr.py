"""图 18。端点关系和预测四格分别取集，均在同一片段键下核算。"""

import numpy as np

from utils.io import need
from .. import ofmr_contract as p4
from ..predict.ofmr import compare_recovery
from .recognition_states import count
from .recognition_59a import compare
from .rmfm import TOL


def links(idx, sides, written, moved, changed, observed):
    """索引均为窗口帧、原槽位、关节。端点和缺失记录双向引用。"""
    endpoints: list[dict] = []
    missing = []
    where: dict = {}
    for i, (pos, frames, ok, flags, different) in enumerate(
        zip(idx, sides, written, moved, changed, strict=True)
    ):
        _, t, p, j = pos
        refs = []
        changed_refs = []
        for frame, modified in zip(frames, flags, strict=True):
            if frame < 0:
                continue
            point = (frame, p, j)
            if point not in where:
                where[point] = len(endpoints)
                endpoints.append(dict(point=list(point), modified=modified, links=[]))
            n = where[point]
            need(endpoints[n]["modified"] == modified, "Inconsistent shared endpoint")
            endpoints[n]["links"].append(i)
            refs.append(n)
            if modified:
                changed_refs.append(n)
        missing.append(
            dict(
                point=[t, p, j],
                native=not observed[t, p, j],
                written=ok,
                endpoints=refs,
                modified=changed_refs,
                changed=different,
            )
        )
    return dict(
        endpoints=endpoints,
        missing=missing,
        counts=dict(
            endpoints=len(endpoints),
            missing=len(missing),
            modified_endpoints=sum(e["modified"] for e in endpoints),
            used=sum(bool(e["modified"]) and e["written"] for e in missing),
            changed=sum(changed),
        ),
    )


def clip(original, control, full):
    for k, y in full.items():
        if k.startswith("trace_") or k in p4.FIELDS:
            need(
                control[k].dtype == y.dtype
                and np.array_equal(control[k], y, equal_nan=y.dtype.kind == "f"),
                f"Unmatched OFMR {k}",
            )
    a, b = (p4.unpack(x, "fill_") for x in (control, full))
    # 3.1 的纯对照只读已存结果，先核对帧、权重、状态及端点位移恒等式。
    result = compare_recovery(a, b)
    valid = a["endpoints"] >= 0
    delta = b["endpoint_xy"][valid] - a["endpoint_xy"][valid]
    flags = np.zeros_like(valid)
    flags[valid] = np.linalg.norm(delta, axis=1) > TOL
    changed = np.zeros_like(a["written"])
    changed[a["written"]] = result["changed"]
    rows = links(
        a["idx"].tolist(),
        a["endpoints"].tolist(),
        a["written"].tolist(),
        flags.tolist(),
        changed.tolist(),
        original["observed"],
    )
    need(
        rows["counts"]["used"] == int(result["used_modified"].sum()),
        "Used endpoint mismatch",
    )
    return rows


def totals(rows, assignment):
    counts = [row["figure18a"]["counts"] for row in rows]
    return dict(
        counts={k: sum(counts[i][k] for i in assignment) for k in counts[0]},
        members={
            k: [j for j, i in enumerate(assignment) if counts[i][k]] for k in counts[0]
        },
    )


def subset(original, raw, ablated, full, labels):
    states = count(original, raw, full, labels)
    matrix = [[0, 0], [0, 0]]
    groups: list[list[list[int]]] = [[[], []], [[], []]]
    members = []
    for i, (s, a, y) in enumerate(zip(states["codes"], ablated, labels, strict=True)):
        if s in ("101", "100"):
            members.append(i)
            row, col = int(a != y), int(s == "100")
            matrix[row][col] += 1
            groups[row][col].append(i)
    need(
        [sum(col) for col in zip(*matrix)]
        == [states["counts"][k] for k in ("101", "100")],
        "Wrong figure 18(b) columns",
    )
    return dict(
        order=["correct", "incorrect"],
        matrix=matrix,
        cells=groups,
        members=members,
        pf=matrix[1][0],
        nf=matrix[0][1],
        all=compare(ablated, full, labels),
        from_raw=compare(raw, full, labels),
        states=states["counts"],
    )
