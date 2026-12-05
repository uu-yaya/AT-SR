"""Weighted nonadjacent offset targets and shared unit directions."""
import math
import numpy as np


def person_scale(coords):
    shoulders = (coords[:, :, 5] + coords[:, :, 6]) * 0.5
    hips = (coords[:, :, 11] + coords[:, :, 12]) * 0.5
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
            keys = np.divide(-np.log(rng.random(len(candidates))), prob,
                             out=np.full(len(candidates), np.inf), where=prob > 0)
        order = np.argsort(keys, kind="stable")
        # 零权重位置不参加抽样；U 恰为 0 的正权重位置仍按其排序位置处理。
        order = order[prob[order] > 0]
    available = eligible.copy()
    accepted = []
    for s, j, t in candidates[order].tolist():
        if available[s, j, t]:
            accepted.append((s, j, t))
            available[s, j, max(0, t-gap+1):t+gap] = False
            if len(accepted) == requested:
                return accepted
    raise ValueError(f"候选已用尽，要求 {requested} 个单帧位置，实际只选到 {len(accepted)} 个")


def draw_direction(rng, point, lengths, guard):
    x, y = map(float, point)
    radius = math.hypot(x, y)
    if any(radius + length < guard or (radius + length == guard and min(radius, length) > 0)
           for length in lengths):
        raise ValueError("此位置没有可按均匀分布抽到且满足全部幅度回零保护的方向")
    retries = 0
    while True:
        angle = float(rng.uniform(0, math.tau))
        ux, uy = math.cos(angle), math.sin(angle)
        if all(math.hypot(x + length*ux, y + length*uy) >= guard for length in lengths):
            return angle, ux, uy, retries
        retries += 1
