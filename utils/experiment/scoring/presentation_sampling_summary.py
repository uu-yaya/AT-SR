"""仅登记已核准的 P0 训练统计。图 16 的真实测试逐片段材料不在本登记内。"""

import csv
from io import BytesIO, StringIO
import json

import numpy as np

from utils.io import need
from .presentation_sampling import (
    LEVELS,
    NAMES,
    SAMPLE,
    TAIL,
    compact,
    estimate,
    omission,
    same,
    source_minima,
    verify_tail,
)

PINS = {
    "tail": "d44925cd1cf8ce7df0bb87b3a9b893bd2f196aec59807de99e86246f6e22bcf3",
    "compact": "c2ca389c2117ad05aae4feb33c151850ba1b16ad434a6739344f0da8cfbdac68",
    "counts": "b77da56db4513cba60038b603db8bee918a3e16143652769e3aaf41fc3eb01f9",
    "sources": "7a6409c08519ac2dcca215491fddfa795de76743034ff99080375b8eaa5a733b",
    "loo": "8abe918eaf38cbe4d01817d22ca7e743b6c03cd62fae1d5bf5f579a001e4bb73",
}

# 表 21(b)(d) 训练行摘录，三档依次为尺度不可用、(0,5)、[5,+∞)。
# 每档为有观测槽位数、中心观测数、连续三帧观测数。单列空槽。
BINS = dict(
    source_sha256="0533df8ff75c8955afcf1131dd8088c9fd7e4b9004691ea76fc5aac77aa897cb",
    split="train",
    videos=31,
    clips=2720,
    empty_slots=213,
    bins=[[0, 0, 0], [0, 0, 0], [32427, 8820144, 8820144]],
)


def _stages(data):
    same(data, BINS, "表 21 训练分档")
    bins = data["bins"]
    occupied, h, t = map(sum, zip(*bins, strict=True))
    n = occupied * 16 * 17
    centers = t - bins[0][2]
    need(
        occupied + data["empty_slots"] == 12 * data["clips"] and n >= h >= t >= centers,
        "表 21 训练分母错误",
    )
    return dict(
        **data,
        occupied_slots=occupied,
        universe=n,
        observed=h,
        triplets=t,
        centers=centers,
        offset_eligible=bins[2][1],
        missing_center=n - h,
        missing_neighbor=h - t,
        invalid_scale=t - centers,
    )


def _table(counts, sources, omitted, short):
    # 只读每视频和每关节汇总。按三种标识匹配，不靠 CSV 物理行号。
    videos = sorted({int(r["来源视频_ID"]) for r in sources})
    need(
        len(videos) == 31
        and len(sources) == 31 * 6 * 17
        and len(counts) == 32 * 6 * 17,
        "训练来源不完整",
    )
    observed = {}
    totals = {}
    for s in sources:
        v, j = int(s["来源视频_ID"]), int(s["COCO_ID"])
        k = s["分位档"], j, v
        n = int(s["该视频合格中心总数"])
        need(
            k not in observed
            and s["关节"] == NAMES[j]
            and n == totals.setdefault(v, n),
            "来源视频或关节错位",
        )
        observed[k] = int(s["该视频超阈C"])
    indexed = {}
    for s in counts:
        j = int(s["COCO_ID"])
        v = int(s["移除视频_ID"]) if s["范围"] == "留一" else None
        k = s["分位档"], v, j
        need(k not in indexed and s["关节"] == NAMES[j], "训练计数重复或关节错位")
        indexed[k] = s

    def row(name, v):
        rows = [indexed[name, v, j] for j in range(17)]
        limit = float(rows[0]["阈值D"])
        result = estimate(
            name,
            limit,
            [int(s["合格N"]) for s in rows],
            [int(s["超阈C"]) for s in rows],
        )
        need(
            result["n"] == sum(totals.values()) - totals.get(v, 0)
            and all(float(s["阈值D"]) == limit for s in rows),
            f"{name}/{v} 留一分母或阈值错误",
        )
        same(
            result["weights"],
            [float(s["证据权重_binary64"]) for s in rows],
            f"{name}/{v} 权重",
        )
        return result

    levels = []
    loo = []
    for name in LEVELS:
        full = row(name, None)
        by_joint = [[observed[name, j, v] for v in videos] for j in range(17)]
        same(list(map(sum, by_joint)), full["exceed"], name + " 按视频回加")
        full.update(source_minima(by_joint))
        full["sources"] = [
            dict(
                joint=j,
                counts=[
                    dict(video=v, count=n) for v, n in zip(videos, vals, strict=True)
                ],
            )
            for j, vals in enumerate(by_joint)
        ]
        levels.append(full)
        loo.extend(omission(full, row(name, v), v) for v in videos)
    expected = {(s["level"], int(s["excluded"])): s for s in omitted}
    need(len(expected) == len(omitted) == 186, "缺少留一统计")
    for r in loo:
        s = expected[r["level"], r["excluded"]]
        for k in (
            "threshold",
            "n",
            "total",
            "counts",
            "exceed",
            "weights",
            "frequencies",
            "delta",
            "tvd",
            "tvd_ratio",
        ):
            same(r[k], json.loads(s[k]), f"{r['level']}/{r['excluded']}/{k}")
    table = compact(levels, loo, videos)
    for r, s in zip(table, short, strict=True):
        for k in (
            "minimum",
            "min_videos",
            "threshold",
            "exceed",
            "median_pct",
            "maximum_pct",
            "valid",
            "videos",
        ):
            same(r[k], json.loads(s[k]), f"{r['level']} 表 24 {k}")
    return dict(
        population=dict(videos=videos, centers=sum(totals.values())),
        levels=levels,
        leave_one_out=loo,
        table24=table,
        threshold_source="P0 full and leave-one-out training counts",
    )


def summary(query, read, refs):
    if query == SAMPLE:
        raise FileNotFoundError("图 16 需要独立的合成抽样明细，训练汇总不含测试片段")
    names = (
        ("tail", "compact", "bins")
        if query == TAIL
        else ("compact", "counts", "sources", "loo")
    )
    for name in names:
        if name not in refs:
            raise FileNotFoundError(f"训练汇总缺 {name}，不得对六点插值")
        if name != "bins":
            need(refs[name]["sha256"] == PINS[name], f"未登记的训练汇总 {name}")

    def rows(k):
        return list(csv.DictReader(StringIO(read(k).decode("utf-8-sig"))))

    short = rows("compact")
    same([r["level"] for r in short], list(LEVELS), "表 24 档位")
    if query == TAIL:
        stats = _stages(read("bins", True))
        levels = [
            dict(
                level=r["level"],
                threshold=float(r["threshold"]),
                total=int(r["exceed"]),
            )
            for r in short
        ]
        with np.load(BytesIO(read("tail")), allow_pickle=False) as z:
            need(
                sorted(z.files) == ["exceed", "rate", "x"], "训练汇总仅允许尾部分布三列"
            )
            curve = {k: z[k] for k in z.files}
        audit = verify_tail(curve, stats["centers"], levels)
        stats["zeros"] = audit["zeros"]
        return dict(population=stats, levels=levels, tail=audit), curve
    return _table(rows("counts"), rows("sources"), rows("loo"), short), None
