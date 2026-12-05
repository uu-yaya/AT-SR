"""Point and body-part temporal gaps from the registered generator."""

import numpy as np

from . import percent


def occupied_slots(coordinates):
    assert coordinates.ndim == 5 and coordinates.shape[-2:] == (17, 2)
    return np.any(coordinates != 0, axis=(1, 3, 4))


def unit_count(percent, n_people):
    assert isinstance(percent, int) and isinstance(n_people, (int, np.integer))
    return max(1, (percent * int(n_people) * 5 + 50) // 100)


def generate_mask(coordinates, condition, seed, parts, *, occupied=None):
    n, t, m, j, c = coordinates.shape
    if c != 2 or condition.get("length", 1) > t:
        raise ValueError("Missing condition is incompatible with coordinate shape")
    assert len(parts) == 5
    if occupied is None:
        occupied = occupied_slots(coordinates)
    mask = np.zeros((n, t, m, j), dtype=bool)
    rng = np.random.default_rng(seed)
    per_clip_units = np.zeros(n, dtype=np.int64)
    if condition["mode"] == "S":
        eligible = np.broadcast_to(occupied[:, None, :, None], mask.shape)
        # 空槽位不占用抽样序列，也不会被注入。
        mask[eligible] = rng.random(int(eligible.sum())) < condition["percent"] / 100
    elif condition["mode"] == "P":
        length = condition["length"]
        assert isinstance(length, int) and 1 <= length <= 15
        for i in range(n):
            people = np.flatnonzero(occupied[i])
            if not len(people):
                continue
            count = unit_count(condition["percent"], len(people))
            per_clip_units[i] = count
            selected = rng.choice(len(people) * 5, size=count, replace=False)
            for unit in selected:
                person = int(people[unit // 5])
                part = parts[unit % 5]
                start = int(rng.integers(0, t - length + 1))
                mask[i, start : start + length, person, part] = True
    else:
        raise ValueError(condition["mode"])
    return mask, {"occupied_people": occupied.sum(axis=1), "units_per_clip": per_clip_units}


PARTS = ([5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16], [0, 1, 2, 3, 4])


def missing_mask(xy, valid, gap, mask_rng):
    missing = np.zeros_like(valid)
    if gap:
        if gap["mode"] not in {"point", "part"} or set(gap) - {"mode", "percent", "length"}:
            raise ValueError("Invalid missing specification")
        length = gap.get("length", 1)
        if type(length) is not int or not 1 <= length <= 15 or (gap["mode"] == "point" and length != 1):
            raise ValueError("Invalid missing length")
        if percent(gap):
            rule = dict(
                mode={"point": "S", "part": "P"}[gap["mode"]], percent=gap["percent"], length=length
            )
            missing = (
                generate_mask(xy[None], rule, mask_rng, PARTS, occupied=valid.any(axis=(0, 2))[None])[0][0]
                & valid
            )
    return missing


def check_inferred_occupancy(valid, missing, occupied, context):
    if occupied is None:
        lost = valid.any(axis=(0, 2)) & ~(valid & ~missing).any(axis=(0, 2))
        if lost.any():
            raise ValueError(f"{context}: slots {np.flatnonzero(lost).tolist()} lost their last observation; "
                             "the reader must provide explicit occupancy")
