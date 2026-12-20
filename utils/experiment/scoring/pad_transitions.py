"""D1(c)。人工偏移的三态转移，行 A、列 B。仅依赖本轮的封存和真值。"""

from fractions import Fraction
from statistics import mean

import numpy as np

from utils.io import need
from ..inputs.acceptance import compare


def endpoint_mask(b):
    """从实际填补记录反查端点。用原观测确认没有遗漏或跨过更近的端点。"""
    obs = b["observed"]
    missing = b["explicit_missing"]
    filled = b["filled"]
    need(
        np.array_equal(missing, b["occupied"][None, :, None] & ~obs & ~b["nonfinite"]),
        "Inconsistent missing positions for endpoint lookup",
    )
    t = np.arange(len(obs))[:, None, None]
    previous = np.maximum.accumulate(np.where(obs, t, -1), axis=0)
    following = np.minimum.accumulate(np.where(obs, t, len(obs))[::-1], axis=0)[::-1]
    left = b["left_frame"]
    right = b["right_frame"]
    need(
        np.array_equal(left, np.where(missing, previous, -1))
        and np.array_equal(
            right, np.where(missing & (following < len(obs)), following, -1)
        ),
        "Wrong fill endpoint or missing-side sentinel",
    )
    need(
        filled.dtype == bool and np.array_equal(filled, (left >= 0) | (right >= 0)),
        "Fill and endpoint membership disagree",
    )
    result = np.zeros_like(obs)
    for frames in (left, right):
        i, p, j = np.nonzero(filled & (frames >= 0))
        result[frames[i, p, j], p, j] = True
    return result


def clip(member, a, b, truth):
    if member["condition"] not in ("C5", "C6"):
        return None
    endpoints = endpoint_mask(b)
    f, p, j = np.nonzero(truth["offset"])
    loc = f - 2, p, j

    # 不以能否判定筛选偏移点。整窗跳过也进入第一行或第一列。
    def state(z):
        return z["can"][loc].astype(int) + z["alarm"][loc]

    return [
        list(v)
        for v in zip(
            f.tolist(),
            b["source_frames"][f].tolist(),
            b["persons"][p].tolist(),
            j.tolist(),
            state(a).tolist(),
            state(b).tolist(),
            endpoints[f, p, j].tolist(),
            strict=True,
        )
    ]


def verify(positions, a, b, truth):
    """从真值与原始端点引用独立回查各列，防止同数错位或换组。"""
    refs: set[tuple[int, int, int]] = set()
    frame, slot, joint = np.nonzero(b["filled"])
    for side in ("left_frame", "right_frame"):
        endpoints = b[side][frame, slot, joint]
        valid = endpoints >= 0
        refs.update(zip(endpoints[valid], slot[valid], joint[valid], strict=True))

    offsets = np.argwhere(truth["offset"])
    need(len(positions) == len(offsets), "Offset transition count differs")
    # 输出顺序由真值的窗口帧、槽索引和关节决定，槽位编号取已核对的原数组。
    for point, (t, p, j) in zip(positions, offsets, strict=True):
        loc = t - 2, p, j
        expected = [
            int(t),
            int(a["source_frames"][t]),
            int(a["persons"][p]),
            int(j),
            2 if a["alarm"][loc] else int(a["can"][loc]),
            2 if b["alarm"][loc] else int(b["can"][loc]),
            (t, p, j) in refs,
        ]
        compare(f"Offset transition at {expected[:4]}", point, expected)


def round_data(condition, batch, rates):
    if condition not in ("C5", "C6"):
        return None
    grid = np.zeros((3, 3), dtype=int)
    split = np.zeros((2, 3, 3), dtype=int)
    for member in batch:
        seen = set()
        for frame, _, person, joint, a, b, endpoint in member["analysis"][
            "transitions"
        ]:
            loc = (frame, person, joint)
            need(loc not in seen, f"Repeated offset at {loc}")
            seen.add(loc)
            need(
                0 <= a < 3 and 0 <= b < 3 and (not endpoint or a == 0),
                f"Invalid transition or A decidable at fill endpoint {loc}",
            )
            grid[a, b] += 1
            split[int(endpoint), a, b] += 1
    need(np.array_equal(grid, split.sum(axis=0)), "Endpoint partitions do not balance")
    total = int(grid.sum())
    rows = grid.sum(axis=1).tolist()
    cols = grid.sum(axis=0).tolist()
    for side, hits in (("A", rows[2]), ("B", cols[2])):
        rec = rates[side]["rec"]
        need(
            (total, hits) == (rec["denominator"], rec["numerator"]),
            f"Offset count or {side} hit margin differs",
        )
    gain = int(grid[:2, 2].sum())
    loss = int(grid[2, :2].sum())
    need(gain - loss == cols[2] - rows[2], "Recall difference does not balance")
    return dict(
        denominator=total,
        counts=grid.tolist(),
        row_totals=rows,
        column_totals=cols,
        percent=percentages(grid, total),
        endpoint=split[1].tolist(),
        non_endpoint=split[0].tolist(),
        recovered_missed=int(grid[0, 1]),
        recovered_hit=int(grid[0, 2]),
        gain=gain,
        loss=loss,
        rec_delta_pp=100 * (gain - loss) / total if total else None,
        reason=None if total else "zero_denominator",
    )


def percentages(grid, n):
    return [[100 * int(v) / n if n else None for v in row] for row in grid]


def heatmap(rounds, condition):
    rows = [r for r in rounds if r["condition"] == condition]
    if not rows:
        return dict(condition=condition, state="not_run")
    valid = [r for r in rows if r["denominator"]]

    def cell(i, j):
        if not valid:
            return None
        return float(
            mean(Fraction(100 * r["counts"][i][j], r["denominator"]) for r in valid)
        )

    return dict(
        condition=condition,
        state="measured" if valid else "undefined",
        reason=None if valid else "zero_denominator",
        draws=[r["draw"] for r in rows],
        denominators=[r["denominator"] for r in rows],
        valid=len(valid),
        total_counts=np.sum([r["counts"] for r in rows], axis=0).tolist(),
        mean_percent=[[cell(i, j) for j in range(3)] for i in range(3)],
    )


def export(rounds):
    return dict(
        rows="A",
        columns="B",
        states=["undecidable", "missed", "hit"],
        positions=["frame", "source_frame", "person", "joint", "A", "B", "endpoint"],
        color_percent=[0, 100],
        rounds=rounds,
        figure_c=heatmap(rounds, "C5"),
        figure_d=heatmap(rounds, "C6"),
    )
