"""图 14、图 16 与表 24。只复核已锁定的合成输入和获准的 P0 训练汇总。"""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

from utils.io import need
from ..inputs.build import fingerprint as fp
from ..pad_contract import checked_bytes, key
from .presentation_archive import document

SCHEMA = "atsr.presentation.sampling.v1"
LEVELS = {f"P{bp / 100:g}": bp for bp in (9900, 9950, 9980, 9990, 9995, 9999)}
FIXED = "P99.9"
NAMES = (
    "鼻",
    "左眼",
    "右眼",
    "左耳",
    "右耳",
    "左肩",
    "右肩",
    "左肘",
    "右肘",
    "左腕",
    "右腕",
    "左髋",
    "右髋",
    "左膝",
    "右膝",
    "左踝",
    "右踝",
)
TAIL = "motion-tail"
WEIGHTS = "weight-stability"
SAMPLE = "joint-sampling"


def same(a, b, where):
    need(fp(a) == fp(b), f"{where} 不符")


def population(observed, scale):
    """只在有观测槽位计 16×17 个位置。按先后顺序使三类排除互斥。"""
    need(
        observed.dtype == bool
        and observed.ndim == 3
        and observed.shape[::2] == (20, 17)
        and scale.shape == (observed.shape[1],),
        "训练窗口布局错误",
    )
    used = observed.any(axis=(0, 2))
    centers = observed[2:18]
    triplets = centers & observed[1:17] & observed[3:19]
    valid = np.isfinite(scale) & (scale > 0)
    estimate = triplets & valid[None, :, None]
    eligible = centers & (valid & (scale >= 5))[None, :, None]
    occupied = int(used.sum())
    n = occupied * 16 * 17
    h, t, r = map(lambda a: int(a.sum()), (centers, triplets, estimate))
    result = dict(
        occupied_slots=occupied,
        empty_slots=int((~used).sum()),
        universe=n,
        observed=h,
        triplets=t,
        centers=r,
        missing_center=n - h,
        missing_neighbor=h - t,
        invalid_scale=t - r,
        offset_eligible=int(eligible.sum()),
        zeros=0,
    )
    return result, estimate


def training(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        need(
            sorted(z.files) == ["anchors", "observed", "scale", "videos", "xy"],
            "合成训练字段不符",
        )
        videos, anchors, observed, scales, xy = (
            z[k] for k in ("videos", "anchors", "observed", "scale", "xy")
        )
    need(
        videos.dtype.kind == anchors.dtype.kind == "i"
        and videos.ndim == 1
        and videos.shape == anchors.shape
        and (videos >= 0).all()
        and (anchors >= 0).all(),
        "训练片段标识错误",
    )
    identities = list(zip(videos.tolist(), anchors.tolist(), strict=True))
    need(
        identities == sorted(set(identities)) and len(set(videos)) == 31,
        "需 31 个训练视频及有序唯一片段",
    )
    need(
        xy.shape == (*observed.shape, 2)
        and observed.ndim == 4
        and len(xy) == len(videos)
        and xy.dtype == scales.dtype == np.float64
        and np.isfinite(xy).all()
        and len(scales) == len(xy),
        "合成训练坐标或尺度布局错误",
    )
    rows = []
    pools = {}
    for (v, a), obs, scale, x in zip(identities, observed, scales, xy, strict=True):
        counts, mask = population(obs, scale)
        t, m, j = np.nonzero(mask)
        t += 2
        delta = x[t, m, j] - 0.5 * (x[t - 1, m, j] + x[t + 1, m, j])
        d = np.hypot(delta[:, 0], delta[:, 1]) / scale[m]
        need(np.isfinite(d).all(), f"训练片段 {v}/{a} 存在非有限偏离")
        counts["zeros"] = int((d == 0).sum())
        pools.setdefault(v, []).append((j, d))
        rows.append(
            dict(
                video=v,
                anchor=a,
                counts=counts,
                by_joint=np.bincount(j, minlength=17).tolist(),
                estimate_bits=np.packbits(mask, bitorder="little").tobytes().hex(),
            )
        )
    pool = {
        v: (
            np.concatenate([r[0] for r in items]),
            np.concatenate([r[1] for r in items]),
        )
        for v, items in pools.items()
    }
    total = {k: sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    return dict(**total, videos=list(pool), clips=len(rows), members=rows), pool


def tail(values):
    unique, counts = np.unique(values, return_counts=True)
    if len(unique) and unique[0] > 0:
        unique = np.insert(unique, 0, 0.0)
        counts = np.insert(counts, 0, 0)
    exceed = len(values) - np.cumsum(counts)
    return dict(x=unique, exceed=exceed, rate=exceed / max(len(values), 1))


def quantiles(n, value_at):
    result = {}
    for name, bp in LEVELS.items():
        if not n:
            result[name] = None
            continue
        i, rem = divmod((n - 1) * bp, 10000)
        x = float(value_at(i))
        result[name] = x + (float(value_at(i + 1)) - x) * (rem / 10000) if rem else x
    return result


def verify_tail(curve, n, levels):
    """用累计频数恢复顺序统计量。阈值等号归入左侧，不计入严格超阈数。"""
    x, e, r = (curve[k] for k in ("x", "exceed", "rate"))
    need(
        n > 0
        and x.ndim == 1
        and x.shape == e.shape == r.shape
        and len(x)
        and x.dtype == r.dtype == np.float64
        and e.dtype.kind == "i"
        and x[0] == 0
        and e[-1] == 0
        and e[0] <= n,
        "缺完整的训练尾部分布或分母错误",
    )
    for i in range(0, len(x), 100000):
        s = slice(i, i + 100001)
        need(
            np.isfinite(x[s]).all()
            and (np.diff(x[s]) > 0).all()
            and (np.diff(e[s]) < 0).all()
            and np.array_equal(e[s] / n, r[s]),
            f"严格超阈阶梯或比例不符 {i}",
        )
    cumulative = n - e
    limits = quantiles(n, lambda i: x[cumulative.searchsorted(i, side="right")])
    for row in levels:
        name = row["level"]
        same(row["threshold"], limits[name], name + " 全精度阈值")
        count = int(e[x.searchsorted(limits[name], side="right") - 1])
        need(count == row["total"], f"{name} 严格超阈计数不符")
    return dict(
        n=n,
        zeros=int(n - e[0]),
        knots=len(x),
        last=float(x[-1]),
        positive_knots=int((e > 0).sum()),
        comparison="D > x",
        step="post",
    )


def exact_weights(counts, exceed):
    need(
        len(counts) == len(exceed) == 17
        and all(
            type(n) is int and type(e) is int and 0 <= e <= n
            for n, e in zip(counts, exceed, strict=True)
        ),
        "逐关节分母或超阈数错误",
    )
    if min(counts) == 0 or not sum(exceed):
        return None
    freq = [Fraction(c, n) for n, c in zip(counts, exceed, strict=True)]
    total = sum(freq)
    return [f / total for f in freq]


def estimate(name, limit, counts, exceed):
    exact = exact_weights(counts, exceed)
    return dict(
        level=name,
        threshold=limit,
        n=sum(counts),
        counts=counts,
        exceed=exceed,
        total=sum(exceed),
        frequencies=[c / n if n else None for n, c in zip(counts, exceed, strict=True)],
        weights=list(map(float, exact)) if exact else None,
        reason="no_centers"
        if not sum(counts)
        else "missing_denominator"
        if min(counts) == 0
        else "no_exceedance"
        if not sum(exceed)
        else None,
    )


def source_minima(by_joint):
    counts = [sum(x) for x in by_joint]
    videos = [sum(v > 0 for v in x) for x in by_joint]
    return dict(
        minimum=min(counts),
        minimum_joints=[j for j, n in enumerate(counts) if n == min(counts)],
        min_videos=min(videos),
        min_video_joints=[j for j, n in enumerate(videos) if n == min(videos)],
    )


def estimate_pool(pool, *, sources=False):
    joints = np.concatenate([j for j, _ in pool.values()])
    values = np.concatenate([x for _, x in pool.values()])
    ordered = np.sort(values)
    limits = quantiles(len(values), ordered.__getitem__)
    counts = np.bincount(joints, minlength=17).tolist()
    result = []
    for name, limit in limits.items():
        chosen = values > limit if limit is not None else np.zeros(len(joints), bool)
        exceed = np.bincount(joints[chosen], minlength=17).tolist()
        row = estimate(name, limit, counts, exceed)
        if sources:
            per_video = {
                v: np.bincount(j[d > limit], minlength=17).tolist()
                if limit is not None
                else [0] * 17
                for v, (j, d) in pool.items()
            }
            row["sources"] = [
                dict(
                    joint=j,
                    counts=[
                        dict(video=v, count=arr[j]) for v, arr in per_video.items()
                    ],
                )
                for j in range(17)
            ]
            row.update(source_minima(list(zip(*per_video.values(), strict=True))))
        result.append(row)
    return result


def omission(full, other, video):
    left, right = (exact_weights(r["counts"], r["exceed"]) for r in (full, other))
    if not left or not right:
        return dict(
            other,
            excluded=video,
            tvd=None,
            delta=None,
            invalid=dict(full=full["reason"], omitted=other["reason"]),
        )
    diff = [b - a for a, b in zip(left, right, strict=True)]
    tvd = sum(map(abs, diff)) / 2
    return dict(
        other,
        excluded=video,
        tvd=float(tvd),
        tvd_ratio=[tvd.numerator, tvd.denominator],
        delta=list(map(float, diff)),
        invalid=None,
    )


def compact(levels, loo, videos):
    expected = {(r["level"], v) for r in levels for v in videos}
    need(
        len(expected) == len(loo) == 186
        and {(r["level"], r["excluded"]) for r in loo} == expected,
        "六档留一视频不完整",
    )
    table = []
    for full in levels:
        name = full["level"]
        rows = [r for r in loo if r["level"] == name]
        values = {
            r["excluded"]: Fraction(*r["tvd_ratio"])
            for r in rows
            if r["tvd"] is not None
        }
        peak = max(values.values(), default=None)
        table.append(
            dict(
                level=name,
                threshold=full["threshold"],
                exceed=full["total"],
                minimum=full["minimum"],
                min_videos=full["min_videos"],
                minimum_joints=full["minimum_joints"],
                min_video_joints=full["min_video_joints"],
                valid=len(values),
                median_pct=float(median(values.values())) * 100 if values else None,
                maximum_pct=float(peak) * 100 if peak is not None else None,
                videos=sorted(k for k, v in values.items() if v == peak),
                invalid=[
                    dict(excluded=r["excluded"], **r["invalid"])
                    for r in rows
                    if r["invalid"]
                ],
            )
        )
    return table


def _check(rows, saved, label):
    need(type(saved) is list and len(saved) == len(rows), f"{label} 数量不符")
    for i, (r, s) in enumerate(zip(rows, saved, strict=True)):
        for k, v in r.items():
            if k == "sources":
                same(
                    v,
                    [dict(joint=j["joint"], counts=j["counts"]) for j in s[k]],
                    f"{label}/{i} 来源视频",
                )
            elif k not in ("minimum_joints", "min_video_joints", "min_videos") and not (
                label == "table24" and k == "invalid"
            ):
                same(v, s[k], f"{label}/{i}/{k}")


def synthetic(query, read):
    stats, pool = training(read("training"))
    evidence = read("evidence", True)
    need(
        evidence["synthetic"] is True
        and evidence["ok"] is True
        and evidence["mode"] == "Verify"
        and evidence["formal"] is False
        and evidence["training"]["videos"] == stats["videos"]
        and evidence["training"]["centers"] == stats["centers"],
        "训练统计与合成范围不符",
    )
    levels = estimate_pool(pool, sources=True)
    _check(levels, evidence["levels"], "levels")
    data = dict(population=stats, levels=levels)
    curve = None
    if query == TAIL:
        curve = tail(np.concatenate([d for _, d in pool.values()]))
        data["tail"] = verify_tail(curve, stats["centers"], levels)
    if query == WEIGHTS:
        loo = []
        for v in pool:
            estimates = estimate_pool({k: rows for k, rows in pool.items() if k != v})
            loo.extend(
                omission(a, b, v) for a, b in zip(levels, estimates, strict=True)
            )
        _check(loo, evidence["leave_one_out"], "leave_one_out")
        table = compact(levels, loo, list(pool))
        _check(table, evidence["table24"], "table24")
        data.update(leave_one_out=loo, table24=table)
    if query == SAMPLE:
        from .presentation_sampling_draws import selections

        frozen = next(r for r in levels if r["level"] == FIXED)
        data.update(selections(read("selections", True), frozen, stats["videos"]))
    return data, curve


def rebuild(query, receipt, digest):
    need(query in (TAIL, WEIGHTS, SAMPLE), "未登记的 P0 抽样项目")
    import os

    receipt = Path(os.path.abspath(receipt))
    doc = document(receipt, digest)
    scope = doc["scope"]
    need(
        doc["schema"] == SCHEMA
        and doc["entry"] == "atsr-inputs"
        and doc["ok"] is True
        and doc["mode"] == "Verify"
        and doc["formal"] is False
        and doc.get("formal_eligible", False) is False
        and doc["level"] == FIXED
        and scope in ("synthetic-Verify", "training-summary-Verify"),
        "仅支持 P99.9 合成或获准 P0 训练汇总核验",
    )
    refs = doc["sources"]
    used = {}

    def read(name, json_file=False):
        if name not in refs:
            raise FileNotFoundError(f"{query} 缺 {name} 明细")
        ref = refs[name]
        path = Path(ref["path"])
        need(
            ref.keys() == {"path", "sha256"}
            and not path.is_absolute()
            and ".." not in path.parts
            and path.as_posix() == ref["path"],
            f"{name} 仅能使用清单下相对路径",
        )
        expected = key(ref["sha256"])
        used[name] = expected
        path = receipt.parent / path
        return document(path, expected) if json_file else checked_bytes(path, expected)

    if scope == "synthetic-Verify":
        result, curve = synthetic(query, read)
    else:
        from .presentation_sampling_summary import summary

        result, curve = summary(query, read, refs)
    source = dict(receipt_sha256=digest, files=used, scope=scope)
    return dict(
        schema="atsr.presentation.sampling.detail.v1",
        query=query,
        formal=False,
        formal_eligible=False,
        source=source,
        scope=scope,
        joints=list(NAMES),
        selected_level=FIXED,
        **result,
    ), curve


def export(out, query, receipt, receipt_sha256, seal, binding):
    from utils.io import save, sha
    from .presentation_sampling_plot import publish

    need(seal is None and binding is None, "P0 使用独立来源清单")
    data, curve = rebuild(query, receipt, receipt_sha256)
    root = out / query
    root.mkdir()
    save(root / "detail.json", data)
    publish(root, data, curve)
    return dict(
        scope=data["scope"],
        source=data["source"],
        pieces=len(data["source"]["files"]),
        files={p.relative_to(out).as_posix(): sha(p) for p in sorted(root.iterdir())},
        centers=data["population"]["centers"],
        level=FIXED,
        automatic="passed",
        template="not_run",
        printing="not_run",
    )
