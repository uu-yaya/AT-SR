"""D1(e) 按签收候选位置复选。补点只验证计算成员关系，不推断单点作用。"""

from fractions import Fraction
from statistics import median

import numpy as np

from utils.io import need
from .presentation_detection_evidence import DRAWS, checked_points, frozen, load, verify

GROUPS = {
    "recovered_hit": ("alarm",),
    "recovered_missed": ("nonpeak", "below"),
    "loss": ("undecidable", "nonpeak", "below"),
    "added": ("alarm",),
}
TRANSFER = {(0, 2): "recovered_hit", (0, 1): "recovered_missed", (2, 0): "loss", (2, 1): "loss"}
REASONS = ("window", "scale", "scores")
ANCHORS = (5, 6, 11, 12)


def choose(kind, points, threshold):
    """先筛首批及最大组，再按精确差值与中位数距离选择。"""
    batches = []
    for batch in (1, 2, 3):
        active = [p for p in points if (p["draw"] or 1) == batch]
        counts = {g: sum(p["group"] == g for p in active) for g in GROUPS[kind]}
        reasons = (
            {g: sum(p["reason"] == g for p in active) for g in REASONS} if kind == "loss" else {}
        )
        versions = [
            dict(condition=c, draw=d, count=sum(p["key"][-1] == int(c[1:]) for p in active))
            for c, d in DRAWS
            if (d or 1) == batch and (kind == "added" or c in ("C5", "C6"))
        ]
        need(
            sum(counts.values()) == len(active) == sum(v["count"] for v in versions)
            and len({tuple(p["key"]) for p in active}) == len(active),
            kind + " 候选重复或错组",
        )
        batches.append(
            dict(batch=batch, count=len(active), groups=counts, reasons=reasons, versions=versions)
        )
    first = next((b for b in batches if b["count"]), None)
    if first is None:
        return dict(state="no_case", batches=batches, first_batch=None, chosen=None)
    group = max(first["groups"], key=first["groups"].get)
    pool = [p for p in points if (p["draw"] or 1) == first["batch"] and p["group"] == group]
    middle = None
    if group == "undecidable":
        reason = max(first["reasons"], key=first["reasons"].get)
        ties = [p for p in pool if p["reason"] == reason]
    else:
        dist = [abs(Fraction(p["score"]) - Fraction(threshold)) for p in pool]
        middle = median(dist)
        best = min(abs(v - middle) for v in dist)
        ties = [p for p, v in zip(pool, dist, strict=True) if abs(v - middle) == best]
    return dict(
        state="selected",
        batches=batches,
        first_batch=first["batch"],
        chosen=min(ties, key=lambda p: p["key"]),
        tied=len(ties),
        median=None if middle is None else float(middle),
        median_exact=None if middle is None else str(middle),
    )


def reason(z, slot):
    if int(z["reject"]):
        return "window"
    scale = z["scale"][slot]
    return "scale" if not np.isfinite(scale) or scale <= 0 else "scores"


def verify_decisions(z, paired, threshold, side):
    scores, valid = z["pre_score"], z["score_valid"]
    need(
        np.array_equal(valid, np.isfinite(scores))
        and np.array_equal(valid, z["score_reason"] == 0)
        and np.array_equal(z["persons"], paired["persons"]),
        side + " 分数有效性或槽位不符",
    )
    domain = paired["eligibility"] != 255
    can = domain & valid[:-2] & valid[1:-1] & valid[2:]
    peak = can & (scores[1:-1] > scores[:-2]) & (scores[1:-1] >= scores[2:])
    alarm = peak & (scores[1:-1] > threshold)
    need(
        np.array_equal(z["detection_domain"][2:18], domain)
        and np.array_equal(can, z["can"])
        and np.array_equal(peak, z["peak"])
        and np.array_equal(alarm, z["alarm"])
        and np.array_equal(alarm, paired["alarm_" + side.lower()])
        and np.array_equal(z["score"], np.where(domain, scores[1:-1], np.nan), equal_nan=True),
        side + " 配对、峰值或报警不符",
    )


def candidates(m, z, paired):
    slots = {int(slot): i for i, slot in enumerate(z["persons"])}
    expected = []
    for i, row in enumerate(m["analysis"]["transitions"] or []):
        t, _, slot, j, a, b, _ = row
        kind = TRANSFER.get((a, b))
        if kind:
            expected.append((kind, i, t, slot, j))
    for i, row in enumerate(m["analysis"]["alarms"]["changes"]):
        t, slot, j = row["frame"], row["person"], row["joint"]
        loc = t - 2, slots[slot], j
        need(
            int(paired["source_frames"][t - 2]) == row["source_frame"]
            and paired["eligibility"][loc] != 255
            and paired["alarm_a"][loc] != paired["alarm_b"][loc]
            and not paired["hit_a"][loc]
            and not paired["hit_b"][loc]
            and row["change"] == ("added" if paired["alarm_b"][loc] else "removed"),
            "未扰动点变动位置不符",
        )
        if row["change"] == "added":
            expected.append(("added", i, t, slot, j))
    for (kind, i, t, slot, j), row in zip(expected, m["analysis"]["cases"], strict=True):
        p = slots[slot]
        loc = t - 2, p, j
        why = None
        score = None
        if z["can"][loc]:
            group = "alarm" if z["alarm"][loc] else "below" if z["peak"][loc] else "nonpeak"
            score = float(z["score"][loc])
        else:
            group = "undecidable"
            why = reason(z, p)
        need(row == [kind, i, group, why, score], m["token"] + " 候选分组或分数不符")
        yield (
            kind,
            dict(
                token=m["token"],
                index=i,
                key=[m["video"], m["anchor"], slot, j, t, int(m["condition"][1:])],
                draw=m["draw"],
                group=group,
                reason=why,
                score=score,
            ),
        )


def decision(z, side, code, t, p, j, tau):
    loc = t - 2, p, j
    can, peak, alarm = [bool(z[k][loc]) for k in ("can", "peak", "alarm")]
    why = "alarm" if alarm else "below" if peak else "nonpeak"
    primary = int(z["primary_reason"][loc])
    if not can:
        why = (
            reason(z, p)
            if side == "B"
            else {
                1: "centre_score",
                2: "neighbour_score",
                3: "five_frames",
                4: "scale",
                5: "reference",
                6: "window",
            }[primary]
        )
    scores = []
    for f in range(t - 1, t + 2):
        idx = f - 1, p, j
        valid = bool(z["score_valid"][idx])
        ref = z["reference_vector"][f - 1, p]
        scores.append(
            dict(
                frame=f,
                source_frame=int(z["source_frames"][f]),
                valid=valid,
                score=float(z["pre_score"][idx]) if valid else None,
                reason=code[int(z["score_reason"][idx])],
                observed=bool(z["observed"][f, p, j]),
                reference_vector=ref.tolist() if np.isfinite(ref).all() else None,
            )
        )
    scale = float(z["scale"][p])
    return dict(
        scores=scores,
        can=can,
        peak=peak,
        alarm=alarm,
        threshold=tau,
        decision=why,
        domain=bool(z["detection_domain"][t, p, j]),
        state=int(z["state"][t, p, j]),
        reject=int(z["reject"]),
        reason=int(z["reason"][loc]),
        primary_reason=primary,
        scale=scale if np.isfinite(scale) else None,
        scale_valid_frames=np.flatnonzero(z["scale_valid_frames"][:, p]).tolist(),
        five_frame_observed=z["observed"][t - 2 : t + 3, p, j].tolist(),
    )


def panel(xy, valid):
    return [
        [
            pt.tolist() if ok and np.isfinite(pt).all() else None
            for pt, ok in zip(frame, mask, strict=True)
        ]
        for frame, mask in zip(xy, valid, strict=True)
    ]


def fill_evidence(b, p):
    xy = b["raw"][:, p]
    observed = b["observed"][:, p]
    missing = b["explicit_missing"][:, p]
    fills = []
    need(np.array_equal(xy[observed], b["temporary"][:, p][observed]), "原有坐标被改写")
    for f, j in np.argwhere(b["filled"][:, p]).tolist():
        need(missing[f, j] and not observed[f, j], "补点状态不符")
        valid = np.flatnonzero(observed[:, j]).tolist()
        left = max((t for t in valid if t < f), default=-1)
        right = min((t for t in valid if t > f), default=-1)
        need(
            max(left, right) >= 0
            and left == b["left_frame"][f, p, j]
            and right == b["right_frame"][f, p, j],
            "填补端点不符",
        )
        actual = b["temporary"][f, p, j]
        expect = (
            xy[max(left, right), j]
            if min(left, right) < 0
            else xy[left, j]
            + (xy[right, j].astype(float) - xy[left, j]) / (right - left) * (f - left)
        )
        need(np.array_equal(actual, expect), "补点数值不符")
        fills.append(
            dict(
                frame=f,
                joint=j,
                left=left,
                right=right,
                xy=actual.tolist(),
                source_frame=int(b["source_frames"][f]),
            )
        )
    return fills


def rank(fills, t):
    active = [x for x in fills if x["roles"]]
    return sorted(active, key=lambda x: (abs(x["frame"] - t), x["frame"], x["joint"]))


def auxiliary(b, p, j, t, fills):
    """从实际填补成员重建参与证据。仅检查原有参考向量与尺度，不构造额外实验。"""
    loc = t - 2, p, j
    poses = b["temporary"][:, p]
    reference = {}
    scales = {}
    if b["can"][loc]:
        for f in range(t - 1, t + 2):
            values = poses[f - 1] - 2 * poses[f] + poses[f + 1]
            ref = np.median(values, axis=0)
            need(
                np.array_equal(ref, b["reference_vector"][f - 1, p])
                and b["score_valid"][f - 1, p, j],
                "同帧参考成员不符",
            )
            reference[str(f)] = dict(values=values.tolist(), median=ref.tolist())
        for f, pose in enumerate(poses):
            xy = pose[list(ANCHORS)]
            distance = float(np.linalg.norm((xy[0] + xy[1]) * 0.5 - (xy[2] + xy[3]) * 0.5))
            valid = bool(np.isfinite(distance) and distance > 0 and (xy != 0).any(1).all())
            need(valid == b["scale_valid_frames"][f, p], "躯干尺度成员不符")
            if valid:
                scales[str(f)] = distance
        need(median(scales.values()) == b["scale"][p], "躯干尺度不符")
    for point in fills:
        f, k = point["frame"], point["joint"]
        used = [int(s) for s in reference if abs(int(s) - f) <= 1]
        roles = []
        if used:
            roles.append("reference")
            if k == j:
                roles.append("direct")
        if k in ANCHORS and str(f) in scales:
            roles.append("scale")
        point.update(
            roles=roles, score_frames=used, reason=None if roles else "not_used_or_ineligible"
        )
    for name, role in (
        ("direct_context_has_fill", "direct"),
        ("motion_reference_has_fill", "reference"),
        ("scale_context_has_fill", "scale"),
    ):
        need(b[name][loc] == any(role in x["roles"] for x in fills), name + " 参与证据不符")
    ordered = rank(fills, t)
    return dict(
        level="participation" if ordered else "no_evidence",
        middle_change="not_tested",
        alarm_change="not_tested",
        fills=fills,
        reference=reference,
        scales=scales,
        eligible=ordered,
        selected=ordered[0] if ordered else None,
    )


def scene(item, m, original, bundles, folder, tau):
    pair = checked_points(folder, m)
    a, b = [load(bundles[s], m, s) for s in "AB"]
    for side, z in zip("AB", (a, b), strict=True):
        verify_decisions(z, pair, tau, side)
    c0 = load(bundles["A"], original, "A")
    _, _, slot, j, t, _ = item["key"]
    p = int(np.flatnonzero(b["persons"] == slot).item())
    need(
        np.array_equal(a["observed"], b["observed"])
        and np.array_equal(a["raw"], b["raw"], equal_nan=True)
        and np.array_equal(c0["persons"], b["persons"])
        and np.array_equal(c0["source_frames"], b["source_frames"])
        and b["observed"][t, p, j],
        "同一来源片段与中心观测不符",
    )
    fills = fill_evidence(b, p)
    aux = auxiliary(b, p, j, t, fills)
    endpoints = {
        f
        for point in fills
        if point["joint"] == j
        for f in (point["left"], point["right"])
        if f >= 0
    }
    panels = dict(
        original=panel(c0["raw"][:, p], c0["observed"][:, p]),
        input=panel(b["raw"][:, p], b["observed"][:, p]),
        temporary=panel(b["temporary"][:, p], (b["observed"] | b["filled"])[:, p]),
    )
    coords = np.array(
        [pt for seq in panels.values() for frame in seq for pt in frame if pt is not None]
    )
    limits = {
        s: [float(col.min()), float(col.max())] for s, col in zip("xy", coords.T, strict=True)
    }
    track = []
    for f in range(20):
        loc = f, p, j
        xy = {k: v[f][j] for k, v in panels.items()}
        missing = None
        if b["explicit_missing"][loc]:
            missing = "injected" if c0["observed"][loc] else "native"
        offset = bool(xy["input"] is not None and xy["original"] != xy["input"])
        track.append(
            dict(
                frame=f,
                source_frame=int(b["source_frames"][f]),
                **xy,
                missing=missing,
                offset=offset,
                filled=bool(b["filled"][loc]),
                nonfinite=bool(b["nonfinite"][loc]),
                endpoint=f in endpoints,
                left=int(b["left_frame"][loc]),
                right=int(b["right_frame"][loc]),
                gap_length=int(b["gap_length"][loc]),
                gap_kind=int(b["gap_kind"][loc]),
            )
        )
    return dict(
        person=slot,
        joint=j,
        frame=t,
        source_frames=b["source_frames"].tolist(),
        source_frame=int(b["source_frames"][t]),
        limits=limits,
        panels=panels,
        trajectory=track,
        A=decision(a, "A", bundles["A"][2], t, p, j, tau),
        B=decision(b, "B", bundles["B"][2], t, p, j, tau),
    ), aux


def examples(report, cases, folder, seal, binding):
    bundles = {s: frozen(path, report, s) for s, path in zip("AB", (seal, binding), strict=True)}
    tau = cases["rule"]["threshold"]
    pools = {k: [] for k in GROUPS}
    members = {m["token"]: m for m in report["members"]}
    clean = {m["source_id"]: m for m in members.values() if m["condition"] == "C0"}
    for m in members.values():
        pair = checked_points(folder, m)
        b = load(bundles["B"], m, "B")
        verify_decisions(b, pair, tau, "B")
        for k, p in candidates(m, b, pair):
            pools[k].append(p)
    selections = {}
    selected = []
    need(set(cases["classes"]) == set(GROUPS), "案例类别不符")
    for kind, pool in pools.items():
        result = choose(kind, pool, tau)
        evidence = cases["classes"][kind]
        verify(evidence, kind, **result)
        selections[kind] = result
        item = result["chosen"]
        if item is None:
            continue
        m = members[item["token"]]
        added = kind == "added"
        rows = m["analysis"]["alarms"]["changes"] if added else m["analysis"]["transitions"]
        source = rows[item["index"]]
        info = {
            k: m[k]
            for k in (
                "token",
                "split",
                "video",
                "anchor",
                "sample",
                "condition",
                "draw",
                "seed",
                "source_id",
                "input_id",
                "observable_id",
                "truth_id",
                "predictions",
            )
        }
        verify(evidence, kind, member=info, table="D1(d)" if added else "D1(c)", source=source)
        case, aux = scene(item, m, clean[m["source_id"]], bundles, folder, tau)
        verify(evidence["case"], kind, **case)
        selected.append(dict(kind=kind, member=info, source=source, case=case, auxiliary=aux))
    return dict(
        rule=cases["rule"], threshold=tau, candidates=pools, selection=selections, examples=selected
    )
