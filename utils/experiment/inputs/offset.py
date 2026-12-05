"""Weighted nonadjacent offset targets and shared unit directions."""

from utils.readers.anatomy import TORSO
from . import percent

import math
import numpy as np


def injection_population(raw, valid, available, frames, names, rule, unit):
    """Select measured players before counting the target and sampling population."""
    needs_scale = unit == "torso_lengths" or "min_scale_px" in rule
    scales = np.ones(raw.shape[1])
    eligible_players = np.ones(raw.shape[1], dtype=bool)
    audit = {}
    if needs_scale:
        joints = [names.index(name) for name in TORSO]
        ls, rs, lh, rh = joints
        complete = valid[:, :, joints].all(axis=-1)
        with np.errstate(invalid="ignore", over="ignore"):
            shoulders = (raw[:, :, ls] + raw[:, :, rs]) * 0.5
            hips = (raw[:, :, lh] + raw[:, :, rh]) * 0.5
            lengths = np.linalg.norm(shoulders - hips, axis=-1)
        measured = complete & np.isfinite(lengths) & (lengths > 0)
        torso = np.zeros(raw.shape[1])
        for slot in np.flatnonzero(measured.any(axis=0)):
            torso[slot] = np.median(lengths[measured[:, slot], slot])
        eligible_players = (torso > 0) & (torso >= rule.get("min_scale_px", 0))
        audit.update(valid_scale_frames=measured.sum(axis=0).tolist(),
                     scale_px=[float(v) if v > 0 else None for v in torso],
                     excluded_scale_slots=np.flatnonzero(~eligible_players).tolist())
        if unit == "torso_lengths":
            scales = torso
    eligible = valid[frames] & eligible_players[None, :, None]
    selectable = eligible & available[frames]
    counts = selectable.sum(axis=0)
    if "weights" in rule:
        weights = np.asarray(rule["weights"], dtype=float)
        if weights.shape != (counts.shape[1],) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Weighted sampling requires one finite nonnegative weight per joint")
        counts = counts[:, weights > 0]
    audit["available_positions_per_slot"] = counts.sum(axis=1).tolist()
    audit["available_positions"] = int(counts.sum())
    return scales, eligible, selectable, audit


def require_scale(audit, rule, context):
    if ("scale_px" in audit and len(audit["excluded_scale_slots"]) == len(audit["scale_px"])
            and percent(rule)):
        raise ValueError(f"{context}: no eligible torso scale; {audit}")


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


def add_offsets(xy, raw, valid, available, displacement, names, pick_rng, angle_rng, context):
    offset = np.zeros_like(available)
    direction = np.zeros_like(xy, dtype=np.float64)
    audit = {}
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
        lo, stop = displacement.get("frame_range", [2, len(xy) - 2])
        spacing = displacement.get("min_gap", 1)
        if (
            not all(type(i) is int for i in (lo, stop, spacing))
            or not 0 <= lo < stop <= len(xy)
            or spacing < 1
        ):
            raise ValueError("Invalid offset frame range or spacing")
        scale, _, eligible, audit = injection_population(
            raw, valid, available, slice(lo, stop), names, displacement, unit
        )
        require_scale(audit, displacement, context)
        audit["target_denominator"] = int(eligible.sum())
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
            direction[frame, person, joint] = dx, dy
            offset[frame, person, joint] = True
    return offset, direction, audit
