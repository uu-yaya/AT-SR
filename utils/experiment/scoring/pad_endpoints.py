"""D4(b) 的两套端点索引。逐人工缺失位置独立回查原观测，不运行 3.1 的恢复。"""

from collections import defaultdict

import numpy as np
from utils.io import need
from ..inputs.acceptance import compare
from . import pad_transitions as d1
from . import pad_endpoint_stats as stats

GAP_COLUMNS = [
    "slot",
    "joint",
    "frame",
    "start",
    "end",
    "artificial",
    "left",
    "right",
    "left_weight",
    "right_weight",
    "kind",
]
ARTIFICIAL_COLUMNS = ["gap_index", "left", "right"]


def trace(z, artificial, ordered):
    mask = d1.endpoint_mask(z)
    obs = z["observed"]
    missing = z["explicit_missing"]
    need(not np.any(artificial & ~missing), "Artificial position is not missing")
    used = sorted(
        [int(m), int(j), int(t)] for t, m, j in zip(*np.nonzero(mask), strict=True)
    )
    index = {tuple(p): i for i, p in enumerate(ordered)}
    need(len(index) == len(ordered), "Duplicate point in endpoint index")
    endpoint = [i for i, (m, j, t) in enumerate(ordered) if mask[t, m, j]]
    refs: dict = defaultdict(list)
    by_missing: dict = defaultdict(list)
    gaps: list = []
    artificial_rows = []
    # 直接查找原观测，独立于 MCTI 保存的左右端点。
    frame = np.arange(len(obs))[:, None, None]
    start = np.maximum.accumulate(np.where(~missing, frame, -1), axis=0) + 1
    end = (
        np.minimum.accumulate(np.where(~missing, frame, len(obs))[::-1], axis=0)[::-1]
        - 1
    )
    need(
        np.array_equal(z["gap_length"], np.where(missing, end - start + 1, 0)),
        "Gap boundaries differ",
    )
    histories = {}
    for t, m, j in np.argwhere(missing).tolist():
        lo, hi = int(z["left_frame"][t, m, j]), int(z["right_frame"][t, m, j])
        kind = (int(lo >= 0) + 2 * int(hi >= 0)) or 4
        need(z["gap_kind"][t, m, j] == kind, f"Wrong gap kind at {(m, j, t)}")
        wl, wr = (
            ((hi - t) / (hi - lo), (t - lo) / (hi - lo))
            if kind == 3
            else (float(lo >= 0), float(hi >= 0))
        )
        n = len(gaps)
        injected = bool(artificial[t, m, j])
        gaps.append(
            [
                m,
                j,
                t,
                int(start[t, m, j]),
                int(end[t, m, j]),
                injected,
                lo,
                hi,
                wl,
                wr,
                kind,
            ]
        )
        for f in (lo, hi):
            if f >= 0 and (m, j, f) in index:
                refs[index[m, j, f]].append(n)
        if not injected:
            continue
        if (m, j) not in histories:
            histories[m, j] = np.flatnonzero(obs[:, m, j]).tolist()
        frames = histories[m, j]
        a = next((i for i in reversed(frames) if i < t), -1)
        b = next((i for i in frames if i > t), -1)
        artificial_rows.append([n, a, b])
        for f in (a, b):
            if f >= 0 and (m, j, f) in index:
                by_missing[index[m, j, f]].append(n)
    compare("MCTI endpoint indices", sorted(refs), endpoint)
    return dict(
        gaps=gaps,
        used=used,
        endpoint=endpoint,
        references=dict(refs),
        artificial_rows=artificial_rows,
        artificial_references=dict(by_missing),
        shared=sorted(refs.keys() & by_missing.keys()),
        mcti_only=sorted(refs.keys() - by_missing.keys()),
        artificial_only=sorted(by_missing.keys() - refs.keys()),
    )


def verify_index(data, z, truth, ordered):
    positions = {tuple(p): i for i, p in enumerate(ordered)}
    refs: dict = defaultdict(list)
    artificial: dict = defaultdict(list)
    rows = []
    used = set()
    for n, (gap, loc) in enumerate(
        zip(data["gaps"], np.argwhere(z["explicit_missing"]).tolist(), strict=True)
    ):
        t, m, j = loc
        lo = int(z["left_frame"][t, m, j])
        hi = int(z["right_frame"][t, m, j])
        injected = bool(truth["missing"][t, m, j])
        need(
            gap[:3] == [m, j, t] and gap[5:8] == [injected, lo, hi],
            f"Wrong gap provenance at {loc}",
        )
        if injected:
            rows.append([n, lo, hi])
        for f in (lo, hi):
            if f < 0:
                continue
            point = m, j, f
            used.add(point)
            if point in positions:
                key = positions[point]
                refs[key].append(n)
                if injected:
                    artificial[key].append(n)
    compare("gap references", data["references"], dict(refs))
    compare("artificial references", data["artificial_references"], dict(artificial))
    compare("artificial rows", data["artificial_rows"], rows)
    compare("used endpoints", data["used"], [list(p) for p in sorted(used)])
    compare("shared", data["shared"], sorted(refs.keys() & artificial.keys()))
    compare("only MCTI", data["mcti_only"], sorted(refs.keys() - artificial.keys()))
    compare(
        "only artificial",
        data["artificial_only"],
        sorted(artificial.keys() - refs.keys()),
    )


def bind(member, z, truth, ordered, without):
    data = trace(z, truth["missing"], ordered)
    expected = d1.endpoint_mask(z)
    indices = [i for i, (m, j, t) in enumerate(ordered) if expected[t, m, j]]
    compare("actual endpoint order", data["endpoint"], indices)
    verify_index(data, z, truth, ordered)
    member["gaps"] = data
    if without is not None:
        rows = d1.clip(member, without, z, truth)
        d1.verify(rows, without, z, truth)
        outcomes = {}
        for t, src, person, j, a, b, endpoint in rows:
            if endpoint:
                need(a == 0, f"Endpoint decidable without MCTI at {(src, person, j)}")
                outcomes[t, person, j] = b
        values = []
        for i in indices:
            m, j, t = ordered[i]
            state = outcomes[t, int(z["persons"][m]), j]
            code = member["points"][i]["state"]
            compare(
                "D1(c) destination", state, 0 if code == 0 else 2 if code == 3 else 1
            )
            values.append(state)
        compare("D1(c) endpoint count", len(values), len(outcomes))
        member["d1"] = values


def collect(clip, gate, groups, destinations):
    base = clip["members"]["C4"]
    for c, acc in groups.items():
        compound = clip["members"][c]
        endpoints = set(compound["gaps"]["endpoint"])
        if destinations[c] is not None:
            for state in compound["d1"]:
                destinations[c][state] += 1
        for i, (x, y) in enumerate(
            zip(base["points"], compound["points"], strict=True)
        ):
            compare(f"{c} stored coordinate at {i}", y["xy"], x["xy"])
            group = "endpoint" if i in endpoints else "nonendpoint"
            change = stats.transition(x, y, gate)
            y.update(group=group, change=change)
            acc[group].append(change)


def report(rounds, comparisons):
    table = {c: stats.aggregate(batch) for c, batch in comparisons.items()}
    figure = {
        c: {
            g: {k: result[k] for k in ("base_rec", "compound_rec", "delta_pp")}
            for g, result in data["groups"].items()
        }
        for c, data in table.items()
    }
    return dict(
        rounds=rounds,
        comparisons=table,
        figure=figure,
        gap_columns=GAP_COLUMNS,
        artificial_columns=ARTIFICIAL_COLUMNS,
    )
