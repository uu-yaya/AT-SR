"""D1(e) 复查。坐标参照只在配对验封后按已选成员提取。"""

import numpy as np

from utils.io import need
from ..inputs.acceptance import compare
from ..predict.pad_baseline import BaselineReason
from ..predict.pad_trace import ScoreReason
from .pad_transitions import endpoint_mask


def check_scores(z, threshold):
    """在候选分组前，从 1–18 帧的有效分数复核中心判定。"""
    s, valid = z["pre_score"], z["score_valid"]
    need(
        valid.dtype == bool
        and np.array_equal(valid, np.isfinite(s))
        and np.array_equal(valid, z["score_reason"] == 0),
        "Case score validity differs",
    )
    domain = z["detection_domain"][z["frames"]]
    can = domain & valid[:-2] & valid[1:-1] & valid[2:]
    peak = can & (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])
    for field, expected in (
        ("score", np.where(domain, s[1:-1], np.nan)),
        ("can", can),
        ("peak", peak),
        ("alarm", peak & (s[1:-1] > threshold)),
    ):
        need(
            np.array_equal(z[field], expected, equal_nan=True),
            f"Case {field} differs from pre-peak scores",
        )


def reason(b, loc):
    """B 的窗口拒绝独立于位置原因位。尺度无效优先于分数不可用。"""
    _, p, _ = loc
    if int(b["reject"]):
        return "window"
    scale = b["scale"][p]
    if not np.isfinite(scale) or scale <= 0:
        need(int(b["reason"][loc]) & 8, "Missing case scale reason")
        return "scale"
    need(int(b["reason"][loc]) & 3, "Missing case score reason")
    return "scores"


def coordinate(x):
    return x.tolist() if np.isfinite(x).all() else None


def decision(side, z, t, p, j, threshold):
    code = BaselineReason if side == "A" else ScoreReason
    scores = []
    loc = t - 2, p, j
    for k in range(t - 2, t + 1):
        f = int(z["score_frames"][k])
        valid = bool(z["score_valid"][k, p, j])
        scores.append(
            dict(
                frame=f,
                source_frame=int(z["source_frames"][f]),
                valid=valid,
                score=float(z["pre_score"][k, p, j]) if valid else None,
                reason=code(int(z["score_reason"][k, p, j])).name,
                observed=bool(z["observed"][f, p, j]),
                reference_vector=coordinate(z["reference_vector"][k, p]),
            )
        )
    can, peak, alarm = (bool(z[k][loc]) for k in ("can", "peak", "alarm"))
    primary = int(z["primary_reason"][loc])
    if not can:
        if side == "B":
            why = reason(z, loc)
        else:
            why = {
                1: "centre_score",
                2: "neighbour_score",
                3: "five_frames",
                4: "scale",
                5: "reference",
                6: "window",
            }[primary]
    else:
        why = "alarm" if alarm else "below" if peak else "nonpeak"
    scale = float(z["scale"][p])
    return dict(
        scores=scores,
        can=can,
        peak=peak,
        alarm=alarm,
        threshold=threshold,
        domain=bool(z["detection_domain"][t, p, j]),
        state=int(z["state"][t, p, j]),
        reject=int(z["reject"]),
        reason=int(z["reason"][loc]),
        primary_reason=primary,
        decision=why,
        scale=scale if np.isfinite(scale) else None,
        scale_valid_frames=np.flatnonzero(z["scale_valid_frames"][:, p]).tolist(),
        five_frame_observed=z["five_frame_observed"][loc].tolist(),
    )


def describe(data, truth, person, joint, frame, threshold):
    """同一球员的三个 20×17 面板，空值断开。显式标注目标轨迹的填补位置。"""
    a, b = data["A"], data["B"]
    matches = np.flatnonzero(b["persons"] == person)
    need(len(matches) == 1, "Unknown or repeated case slot")
    p = int(matches[0])
    j = joint
    for z in (a, b):
        check_scores(z, threshold)
    endpoints = endpoint_mask(b)
    ref = truth["reference_observed"][:, p]
    obs = b["observed"][:, p]
    filled = b["filled"][:, p]
    need(obs[frame, j], "Case centre is not observed")
    original = truth["reference"][:, p]
    raw = b["raw"][:, p]
    temp = b["temporary"][:, p]
    unperturbed = obs & ~truth["offset"][:, p]
    need(
        np.array_equal(raw[unperturbed], original[unperturbed]),
        "Case reference mismatch",
    )
    need(np.array_equal(temp[obs], raw[obs]), "Case observation changed during fill")
    panels = {}
    extents = []
    for name, values, mask in (
        ("original", original, ref),
        ("input", raw, obs),
        ("temporary", temp, obs | filled),
    ):
        visible = mask & np.isfinite(values).all(-1)
        panels[name] = [
            [xy.tolist() if ok else None for xy, ok in zip(row, m, strict=True)]
            for row, m in zip(values, visible, strict=True)
        ]
        extents.append(values[visible])
    points = np.concatenate(extents)
    limits = {
        key: [float(col.min()), float(col.max())]
        for key, col in zip(("x", "y"), points.T, strict=True)
    }
    track = []
    for t in range(len(raw)):
        loc = t, p, j
        missing = None
        if b["explicit_missing"][loc]:
            missing = "injected" if truth["missing"][loc] else "native"
        left, right = (int(b[k][loc]) for k in ("left_frame", "right_frame"))
        if filled[t, j]:
            if left < 0 or right < 0:
                expected = raw[max(left, right), j]
            else:
                slope = (raw[right, j].astype(float) - raw[left, j]) / (right - left)
                expected = raw[left, j] + slope * (t - left)
            need(
                np.array_equal(temp[t, j], expected, equal_nan=True),
                "Case fill coordinate differs",
            )
        track.append(
            dict(
                frame=t,
                source_frame=int(b["source_frames"][t]),
                original=panels["original"][t][j],
                input=panels["input"][t][j],
                temporary=panels["temporary"][t][j],
                missing=missing,
                offset=bool(truth["offset"][loc]),
                nonfinite=bool(b["nonfinite"][loc]),
                filled=bool(filled[t, j]),
                left=left,
                right=right,
                endpoint=bool(endpoints[loc]),
                gap_length=int(b["gap_length"][loc]),
                gap_kind=int(b["gap_kind"][loc]),
            )
        )
    return dict(
        person=person,
        joint=j,
        frame=frame,
        source_frame=int(b["source_frames"][frame]),
        source_frames=b["source_frames"].tolist(),
        limits=limits,
        panels=panels,
        trajectory=track,
        A=decision("A", a, frame, p, j, threshold),
        B=decision("B", b, frame, p, j, threshold),
    )


def verify(case, b, truth, person, joint, frame):
    """沿原槽位回到验封数组，防止两个导出字段错用同一份坐标。"""
    compare(
        "Case position",
        [case[k] for k in ("person", "joint", "frame")],
        [person, joint, frame],
    )
    p = int(np.flatnonzero(b["persons"] == person).item())
    frames = b["source_frames"].tolist()
    compare("Case frames", case["source_frames"], frames)
    rows = case["trajectory"]
    compare("Case trajectory length", len(rows), len(frames))
    sources = {
        "original": (truth["reference"], truth["reference_observed"]),
        "input": (b["raw"], b["observed"]),
        "temporary": (b["temporary"], b["observed"] | b["filled"]),
    }
    for t, row in enumerate(rows):
        loc = t, p, joint
        compare(
            "Case trajectory frame", [row["frame"], row["source_frame"]], [t, frames[t]]
        )
        for name, (coords, valid) in sources.items():
            xy = coordinate(coords[loc]) if valid[loc] else None
            compare(f"Case panel {name}[{t}]", case["panels"][name][t][joint], xy)
            compare(f"Case trajectory {name}[{t}]", row[name], xy)
