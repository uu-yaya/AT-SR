"""图 16。用已锁定的合成候选和逐轮有序清单复核 C4 与 C13。"""

from math import fsum, isclose, isfinite
from statistics import mean, stdev

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from .presentation_sampling import FIXED, same

DRAWS = (1, 2, 3)
GROUPS = {"C4": "weighted", "C13": "uniform"}


def _point(p, slots, where):
    need(
        type(p) is list
        and len(p) == 3
        and all(
            type(i) is int and 0 <= i < limit
            for i, limit in zip(p, (slots, 17, 20), strict=True)
        ),
        f"{where} 槽位、关节或帧号无效",
    )
    return tuple(p)


def pool(clip, screening, where):
    """原始计划从 E 计算。共同池只扣除两张筛选掩码，权重为零只影响 C4。"""
    scales = clip["scale"]
    need(
        type(scales) is list
        and len(scales) > 0
        and all(s is None or (type(s) in (float, int) and isfinite(s)) for s in scales),
        f"{where} 参考尺度错误",
    )
    observed = np.asarray(clip["observed"])
    need(
        observed.dtype == bool and observed.shape == (20, len(scales), 17),
        f"{where} 观测布局错误",
    )
    t, m, j = np.nonzero(observed[2:18])
    e = {
        (s, v, i + 2)
        for i, s, v in zip(t.tolist(), m.tolist(), j.tolist(), strict=True)
        if scales[s] is not None and scales[s] >= 5
    }
    need(screening.keys() == {"Rand", "Part-5f"}, f"{where} 两种缺失清单不全")
    common = e.copy()
    for name, points in screening.items():
        need(type(points) is list, f"{where} 筛选掩码不是数组")
        excluded = {_point(p, len(scales), where) for p in points}
        need(
            len(excluded) == len(points)
            and all(observed[t, s, j] for s, j, t in excluded),
            f"{where} {name} 掩码重复或无原始观测",
        )
        common -= excluded
    return common, len(e), (len(e) + 10) // 20


def check_selection(clip, item, common, e, plan, name, weights, where):
    where += f"/{name}"
    weighted = name == "C4"
    need(
        item["condition"] == name
        and item["multiplier"] == 2
        and item["state"] == ("selected" if plan else "skipped")
        and item["pool_sha256"] == fp(sorted(common)),
        f"{where} 条件、共同池或 2L 不符",
    )
    need(
        type(item["points"]) is list
        and type(item["vectors"]) is list
        and len(item["points"]) == len(item["vectors"]) == plan
        and all(
            type(item[k]) is int and item[k] == v
            for k, v in (("e", e), ("N", plan), ("actual", plan))
        ),
        f"{where} 计划数或实际点数不符",
    )
    reason = None
    if not plan:
        if e:
            reason = "below_half"
        elif np.any(clip["observed"][2:18]):
            reason = "scale_excluded"
        else:
            reason = "no_observed_center"
    same(item["zero_reason"], reason, where + " 跳过原因")
    if weighted:
        need(item["weight_id"] == fp(weights), f"{where} 冻结权重错误")
    else:
        need(
            item.keys().isdisjoint(
                {"weights", "weight_id", "weight_version", "weight_sha256"}
            ),
            f"{where} 均匀抽样不得依赖权重",
        )
    blocked = set()
    counts = [0] * 17
    for p, v in zip(item["points"], item["vectors"], strict=True):
        s, j, t = _point(p, len(clip["scale"]), where)
        need(
            (s, j, t) in common
            and (s, j, t) not in blocked
            and (not weighted or weights[j] > 0),
            f"{where} 第 {p} 点不在可用池、重复或相邻",
        )
        need(
            type(v) is list
            and len(v) == 2
            and all(type(x) in (int, float) and isfinite(x) for x in v)
            and isclose(
                float(np.linalg.norm(v)),
                2 * clip["scale"][s],
                abs_tol=1e-9,
                rel_tol=1e-12,
            ),
            f"{where} 第 {p} 点位移并非 2L",
        )
        blocked.update((s, j, t + i) for i in (-1, 0, 1))
        counts[j] += 1
    same(item["counts"], counts, where + " 逐关节实选")
    return counts


def distribution(counts, weights):
    rounds = []
    for i, values in enumerate(counts, 1):
        n = sum(values)
        p = [v / n for v in values] if n else None
        row = dict(
            draw=i,
            counts=values,
            denominator=n,
            proportions=p,
            zero_reason=None if n else "no_selected_points",
        )
        if weights is not None:
            row["tvd"] = (
                fsum(abs(x - y) for x, y in zip(p, weights, strict=True)) / 2
                if p
                else None
            )
        rounds.append(row)
    valid = [r for r in rounds if r["proportions"] is not None]
    result = dict(
        rounds=rounds,
        valid_draws=[r["draw"] for r in valid],
        mean_proportions=[mean(r["proportions"][i] for r in valid) for i in range(17)]
        if valid
        else None,
    )
    if weights is not None:
        values = [r["tvd"] for r in valid]
        result.update(
            weights=weights,
            tvd_mean=mean(values) if values else None,
            tvd_sample_sd=stdev(values) if len(values) > 1 else None,
        )
    else:
        result["reference"] = 1 / 17
    return result


def selections(doc, frozen, training_videos):
    need(
        doc["mode"] == "Verify"
        and doc["scope"] == "synthetic-Verify"
        and doc["formal"] is False
        and doc["split"] == "test",
        "仅接受合成测试选点清单",
    )
    weights = frozen["weights"]
    need(weights is not None and frozen["level"] == FIXED, "P99.9 权重无定义")
    same(
        doc["frozen"],
        {
            k: frozen[k]
            for k in (
                "level",
                "threshold",
                "weights",
                "frequencies",
                "counts",
                "exceed",
            )
        },
        "P99.9 冻结版本",
    )
    members = doc["members"]
    need(type(members) is list and members, "缺逐片段选点清单")
    counts = {name: [[0] * 17 for _ in DRAWS] for name in GROUPS}
    keys = []
    identities = {k: [] for k in GROUPS}
    for m in members:
        v, a = m["video"], m["anchor"]
        need(
            type(v) is int
            and type(a) is int
            and v >= 0
            and a >= 0
            and v not in training_videos,
            f"测试片段划分错误 {v}/{a}",
        )
        keys.append([v, a])
        source = {k: m[k] for k in ("video", "anchor", "observed", "scale")}
        same(m["source_id"], fp(source), f"{v}/{a} 输入身份")
        need(type(m["rounds"]) is list and len(m["rounds"]) == 3, f"{v}/{a} 缺轮次")
        for d, r in zip(DRAWS, m["rounds"], strict=True):
            where = f"{v}/{a}/{d}"
            same([r["draw"], r["seed"]], [d, (36, 4, 5)[d - 1]], where + " 轮次")
            common, e, n = pool(m, r["screening"], where)
            for c in GROUPS:
                item = r[c]
                bins = check_selection(m, item, common, e, n, c, weights, where)
                for j, count in enumerate(bins):
                    counts[c][d - 1][j] += count
                identities[c].append(
                    fp([m["source_id"], d, r["seed"], r["screening"], item])
                )
    need(
        keys == sorted(keys) and len(set(map(tuple, keys))) == len(keys),
        "合成片段重复或乱序",
    )
    same(keys, doc["roster"], "实选名册")
    result = {}
    for c, group in GROUPS.items():
        stats = distribution(counts[c], weights if c == "C4" else None)
        saved = doc["distribution"][group]
        if c == "C4":
            same(saved["weight_sha256"], fp(weights), "实选权重摘要")
        else:
            need(
                saved.keys().isdisjoint({"weights", "weight_sha256", "weight_version"}),
                "均匀组统计不得依赖权重",
            )
        for k, v in stats.items():
            if k == "valid_draws":
                continue
            if k == "rounds":
                v = [dict(row, members=len(keys)) for row in v]
            same(v, saved[k], f"{c} 实选分布 {k}")
        result[group] = stats
    return dict(
        frozen=doc["frozen"],
        distribution=result,
        roster=keys,
        selections=members,
        selection_sha256={k: fp(v) for k, v in identities.items()},
    )
