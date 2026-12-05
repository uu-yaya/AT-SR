"""Weighted nonadjacent offset targets and shared unit directions."""

from utils.readers.anatomy import TORSO
from . import percent

import math
import numpy as np


def person_scale(coords, joints=(5, 6, 11, 12)):
    ls, rs, lh, rh = joints
    shoulders = (coords[:, :, ls] + coords[:, :, rs]) * 0.5
    hips = (coords[:, :, lh] + coords[:, :, rh]) * 0.5
    return np.median(np.linalg.norm(shoulders - hips, axis=-1), axis=0)


def ordered_positions(eligible, mode, rng, weights, requested, gap):
    candidates = np.argwhere(eligible)
    if not requested:
        return []
    if mode == "uniform":
        order = rng.permutation(len(candidates))
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (eligible.shape[1],) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("加权抽样需要每个关节的非负有限权重")
        prob = weights[candidates[:, 1]]
        with np.errstate(divide="ignore"):
            keys = np.divide(
                -np.log(rng.random(len(candidates))),
                prob,
                out=np.full(len(candidates), np.inf),
                where=prob > 0,
            )
        order = np.argsort(keys, kind="stable")
        # 零权重位置不参加抽样；U 恰为 0 的正权重位置仍按其排序位置处理。
        order = order[prob[order] > 0]
    available = eligible.copy()
    accepted = []
    for s, j, t in candidates[order].tolist():
        if available[s, j, t]:
            accepted.append((s, j, t))
            available[s, j, max(0, t - gap + 1) : t + gap] = False
            if len(accepted) == requested:
                return accepted
    raise ValueError(f"候选已用尽，要求 {requested} 个单帧位置，实际只选到 {len(accepted)} 个")


def draw_direction(rng, point, lengths, guard):
    x, y = map(float, point)
    radius = math.hypot(x, y)
    if any(
        radius + length < guard or (radius + length == guard and min(radius, length) > 0)
        for length in lengths
    ):
        raise ValueError("此位置没有可按均匀分布抽到且满足全部幅度回零保护的方向")
    retries = 0
    while True:
        angle = float(rng.uniform(0, math.tau))
        ux, uy = math.cos(angle), math.sin(angle)
        if all(math.hypot(x + length * ux, y + length * uy) >= guard for length in lengths):
            return angle, ux, uy, retries
        retries += 1


def add_offsets(xy, raw, available, displacement, names, pick_rng, angle_rng):
    offset = np.zeros_like(available)
    if displacement:
        allowed = {"percent", "pixels", "torso_lengths", "sampling", "weights", "min_gap", "frame_range"}
        if set(displacement) - allowed or len({"pixels", "torso_lengths"} & displacement.keys()) != 1:
            raise ValueError("Specify exactly one offset magnitude")
        mode = displacement.get("sampling", "uniform")
        if mode not in {"uniform", "weighted"} or (mode == "weighted") != ("weights" in displacement):
            raise ValueError("Weighted sampling requires joint weights")
        unit = "pixels" if "pixels" in displacement else "torso_lengths"
        magnitude = displacement[unit]
        if not np.isfinite(magnitude) or magnitude <= 0:
            raise ValueError("Offset magnitude must be positive")
        scale = (
            person_scale(raw, [names.index(n) for n in TORSO])
            if unit == "torso_lengths"
            else np.ones(xy.shape[1])
        )
        lo, stop = displacement.get("frame_range", [2, len(xy) - 2])
        spacing = displacement.get("min_gap", 1)
        if (
            not all(type(i) is int for i in (lo, stop, spacing))
            or not 0 <= lo < stop <= len(xy)
            or spacing < 1
        ):
            raise ValueError("Invalid offset frame range or spacing")
        eligible = available[lo:stop] & (np.isfinite(scale) & (scale > 0))[None, :, None]
        count = math.floor(eligible.sum() * percent(displacement) / 100 + 0.5)
        selected = ordered_positions(
            eligible.transpose(1, 2, 0),
            mode,
            np.random.default_rng(pick_rng),
            displacement.get("weights"),
            count,
            spacing,
        )
        rng = np.random.default_rng(angle_rng)
        for person, joint, t in selected:
            frame = t + lo
            length = magnitude * scale[person]
            _, dx, dy, _ = draw_direction(rng, raw[frame, person, joint], [length], 1e-8)
            xy[frame, person, joint] += length * np.array([dx, dy])
            offset[frame, person, joint] = True
    return offset
