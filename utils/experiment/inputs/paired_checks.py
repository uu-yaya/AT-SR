"""从原始观测、筛选清单和有序方向独立还原受扰坐标，核验各分路的实际存储。"""

import numpy as np

from .directions import MULTIPLIERS, verify_landing
from .manifests import content
from .selection import segment_bounds


def equal(field, actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(
            f"{field}: expected {b.shape} {b.dtype}, got {a.shape} {a.dtype}"
        )
    if not np.array_equal(a, b):
        index = tuple(np.argwhere(a != b)[0].tolist())
        raise ValueError(f"{field} at {index}: expected {b[index]}, got {a[index]}")


def check_selection(raw, population, selection, masks):
    observed = raw.observed
    usable = population["E"] & ~(masks[0] | masks[1])
    for mask in masks:
        equal("native missing marked artificial", mask & ~observed, np.zeros_like(mask))
    # 从选点清单的连续段重建可选位置。摘要不等时应先定位实际差异。
    stored = np.zeros_like(usable)
    for m, j, start, length in selection["bounds"]["segments"]:
        stored[start : start + length, m, j] = True
    active = (
        usable
        if selection["group"] == "uniform"
        else usable & (np.asarray(selection["weights"])[None, None, :] > 0)
    )
    equal("available position", active, stored)
    if selection["pool"] != dict(
        size=int(usable.sum()), members=content(usable.transpose(1, 2, 0))
    ):
        raise ValueError(
            f"{raw.name}: common pool expected {selection['pool']}, got {content(usable.transpose(1, 2, 0))}"
        )
    usable = active
    if selection["bounds"] != segment_bounds(usable.transpose(1, 2, 0)):
        raise ValueError(f"{raw.name}: eligible segment bounds differ")
    points = selection["points"]
    if len(points) != selection["N"] or len(points) != selection["actual"]:
        raise ValueError(
            f"{raw.name}: expected {selection['N']} positions, got {len(points)}"
        )
    if points and selection["attempts"][-1]["order"] != points:
        raise ValueError(f"{raw.name}: selection order changed")
    for m, j, t in points:
        if not usable[t, m, j]:
            raise ValueError(
                f"{raw.name}: expected available at {(m, j, t)}, got excluded"
            )
        usable[t - 1 : t + 2, m, j] = False


def check_directions(clip, selection, scales, row):
    for i, (position, point) in enumerate(
        zip(selection["points"], row["points"], strict=True)
    ):
        m, j, t = position
        if (
            point["order"] != i
            or point["point"] != position
            or point["frame"] != int(clip.frames[t])
            or point["scale"] != scales[m]
            or point["state"] != "accepted"
        ):
            raise ValueError(f"Direction order or scale mismatch at {position}")
        for k, p in zip(MULTIPLIERS, point["landings"], strict=True):
            verify_landing(
                clip.xy[t, m, j],
                scales[m],
                k,
                point["angle"],
                point["unit"],
                np.asarray(p),
            )


def check_stored(clip, masks, condition, row, multiplier, obs, truth):
    """独立以 C4 或 C3 为基准写入对应的一张新增缺失掩码，单跑同样逐点核对。"""
    missing = (
        masks[0]
        if condition in {"C5", "C7"}
        else masks[1]
        if condition == "C6"
        else np.zeros_like(clip.observed)
    )
    xy = clip.xy.astype(np.float64)
    offset = np.zeros_like(missing)
    unit = np.zeros_like(xy)
    for p in row["points"]:
        m, j, t = p["point"]
        offset[t, m, j] = True
        unit[t, m, j] = p["unit"]
        xy[t, m, j] += (multiplier * p["scale"]) * unit[t, m, j]
    equal(
        "missing and offset overlap",
        truth["missing"] & truth["offset"],
        np.zeros_like(offset),
    )
    equal("missing", truth["missing"], missing)
    equal("offset", truth["offset"], offset)
    equal("direction", truth["direction"], unit)
    equal("reference", truth["reference"], clip.xy)
    equal("reference_observed", truth["reference_observed"], clip.observed)
    xy[missing] = 0
    visible = dict(
        xy=xy,
        observed=clip.observed & ~missing,
        occupied=clip.occupied,
        persons=clip.persons,
        frames=clip.frames,
        anchor=clip.anchor,
        ball=clip.ball,
    )
    if clip.joint_types is not None:
        visible["joint_types"] = clip.joint_types
    if set(visible) != set(obs) or set(truth) != {
        "reference",
        "reference_observed",
        "missing",
        "offset",
        "direction",
    }:
        raise ValueError("Unexpected observable or evaluation fields")
    for key, value in visible.items():
        equal(key, obs[key], value)
    actual = obs["xy"]
    for p in row["points"]:
        m, j, t = p["point"]
        verify_landing(
            clip.xy[t, m, j],
            p["scale"],
            multiplier,
            p["angle"],
            p["unit"],
            actual[t, m, j],
        )
