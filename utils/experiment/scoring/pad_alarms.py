"""D1(d)。中心区全部未扰动点作分母，缺口距离只用于追溯报警变动。"""

from collections import Counter
import numpy as np

from utils.io import need
from ..inputs.acceptance import compare
from ..inputs.manifests import PART_NAMES, PART_JOINTS

PART_BY_JOINT = {
    j: name
    for name, joints in zip(PART_NAMES, PART_JOINTS, strict=True)
    for j in joints
}
STRATA = ("neither", "A_only", "B_only", "both")
STATES = ("neither", "removed", "added", "both")


def nearest(t, missing, injected):
    """同一轨迹第 0–19 帧，等距帧不择一。"""
    frames = np.flatnonzero(missing)
    if not frames.size:
        return None, []
    distance = abs(frames - t)
    d = int(distance.min())
    return d, [
        [int(u), "injected" if injected[u] else "native"] for u in frames[distance == d]
    ]


def clip(member, a, b, truth):
    ref, art = truth["reference_observed"], truth["missing"]
    mask = (ref & ~art & ~truth["offset"])[2:18]
    missing = b["explicit_missing"]
    need(
        np.array_equal(a["explicit_missing"], missing)
        and not (art & ~missing).any()
        and not (missing & ref & ~art).any(),
        "Inconsistent explicit missing sources",
    )
    for z in (a, b):
        need(not (z["alarm"] & ~z["can"]).any(), "Alarm in structural zero")
    groups = a["can"].astype(np.uint8) + 2 * b["can"].astype(np.uint8)
    states = a["alarm"].astype(np.uint8) + 2 * b["alarm"].astype(np.uint8)
    cells = np.bincount((4 * groups + states)[mask], minlength=16).reshape(4, 4)
    changes = []
    for i, p, j in zip(*np.nonzero(mask & (a["alarm"] ^ b["alarm"]))):
        t = int(i + 2)
        d, where = nearest(t, missing[:, p, j], art[:, p, j])
        if d is not None and d <= 2:
            need(not a["can"][i, p, j], f"A requires five observations at {(t, p, j)}")
        changes.append(
            dict(
                frame=t,
                source_frame=int(b["source_frames"][t]),
                person=int(b["persons"][p]),
                joint=int(j),
                part=PART_BY_JOINT[int(j)],
                stratum=STRATA[groups[i, p, j]],
                change=STATES[states[i, p, j]],
                distance=d,
                nearest=where,
                gap="nearest" if where else "no_gap",
            )
        )
    return dict(cells=cells.tolist(), changes=changes)


def check_clip(detail):
    cells = np.asarray(detail["cells"])
    need(
        cells.shape == (4, 4) and cells.dtype.kind in "iu" and (cells >= 0).all(),
        "Invalid UAR counts",
    )
    seen = set()
    counts: Counter = Counter()
    for point in detail["changes"]:
        loc = point["frame"], point["person"], point["joint"]
        need(loc not in seen, "Duplicate alarm change")
        seen.add(loc)
        counts[point["stratum"], point["change"]] += 1
    expected = {
        (s, state): int(cells[i, k])
        for i, s in enumerate(STRATA)
        for k, state in enumerate(STATES)
        if k in (1, 2) and cells[i, k]
    }
    need(counts == expected, "Missing or misclassified alarm change")
    # 判定资格与报警均按 A=1、B=2 编码。报警位必须是资格位的子集。
    for i, k in zip(*np.nonzero(cells)):
        need((i & k) == k, f"Structural zero conflict: {STRATA[i]} / {STATES[k]}")
    return cells


def verify(detail, a, b, truth):
    """返回逐点记录后，再由已验封数组核对分层计数、变动集合和全窗来源。"""
    cells = check_clip(detail)
    mask = (truth["reference_observed"] & ~(truth["missing"] | truth["offset"]))[2:18]
    for i, stratum in enumerate(STRATA):
        group = mask & (a["can"] == bool(i & 1)) & (b["can"] == bool(i & 2))
        for k, state in enumerate(STATES):
            hits = group & (a["alarm"] == bool(k & 1)) & (b["alarm"] == bool(k & 2))
            need(
                cells[i, k] == np.count_nonzero(hits),
                f"Wrong alarm count at {stratum}/{state}",
            )

    points = {(v["frame"], v["person"], v["joint"]): v for v in detail["changes"]}
    for i, p, j in np.argwhere(mask & (a["alarm"] != b["alarm"])):
        t, person, joint = int(i + 2), int(a["persons"][p]), int(j)
        loc = t, person, joint
        # 缺失掩码已逐侧由公开输入复原并核对。独立遍历整条轨迹，保留全部最短距离。
        gaps = np.flatnonzero(a["explicit_missing"][:, p, j]).tolist()
        distance = min((abs(u - t) for u in gaps), default=None)
        sources = [
            [u, "injected" if truth["missing"][u, p, j] else "native"]
            for u in gaps
            if abs(u - t) == distance
        ]
        side = "added" if b["alarm"][i, p, j] else "removed"
        common = a["can"][i, p, j] and b["can"][i, p, j]
        expected = dict(
            frame=t,
            source_frame=int(a["source_frames"][t]),
            person=person,
            joint=joint,
            part=PART_BY_JOINT[joint],
            stratum="both" if common else ("B_only" if side == "added" else "A_only"),
            change=side,
            distance=distance,
            nearest=sources,
            gap="nearest" if gaps else "no_gap",
        )
        compare(f"Alarm change at {loc}", points.pop(loc, None), expected)
    need(not points, "Unexpected alarm change")


def totals(row):
    neither, removed, added, both = map(int, row)
    return dict(
        points=neither + removed + added + both,
        both=both,
        added=added,
        removed=removed,
        neither=neither,
        net=added - removed,
    )


def round_data(condition, batch, rates):
    cells = np.zeros((4, 4), dtype=np.int64)
    for m in batch:
        cells += check_clip(m["analysis"]["alarms"])
    strata = {STRATA[i]: totals(cells[i]) for i in (3, 2, 1, 0)}
    total = totals(cells.sum(axis=0))
    n = total["points"]
    for side, field in (("A", "removed"), ("B", "added")):
        alarms = total["both"] + total[field]
        rates_side = rates[side]
        uar = rates_side["uar"]
        need(
            (n, alarms) == (uar["denominator"], uar["numerator"]),
            f"Unperturbed count or alarm margin differs for {side}",
        )
        need(
            alarms + rates_side["rec"]["numerator"]
            == rates_side["prec"]["denominator"],
            f"Alarm and hit conservation failed for {side}",
        )
    return dict(
        strata=strata,
        total=total,
        uar_delta_pp=100 * total["net"] / n if n else None,
        reason=None if n else "zero_denominator",
    )


def export(rounds):
    return dict(
        rounds=rounds,
        group_order=list(reversed(STRATA)),
        cell_rows=STRATA,
        cell_columns=STATES,
        structural_zeros={
            s: [state for k, state in enumerate(STATES) if (i & k) != k]
            for i, s in enumerate(STRATA)
        },
        body_parts=dict(zip(PART_NAMES, PART_JOINTS, strict=True)),
    )
