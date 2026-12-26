"""每次排除一个来源视频，重算时序偏离阈值及关节频率。无需选择分位数。"""

from itertools import groupby

import numpy as np

from utils.experiment.inputs.weight_evidence import compare, estimates, stability
from utils.io import need, save
from utils.readers.anatomy import COCO


def by_video(stream, dtype, clips):
    """按视频读回逐点暂存，一次最多展开一个视频，保留各关节有序序列。"""
    stream.seek(0)
    data = {}
    for key, members in groupby(clips, key=lambda r: int(r["sample_id"].split("-")[0])):
        need(key not in data, "Training clips must be grouped by video")
        count = sum(item["centers_d"] for item in members)
        values = np.fromfile(stream, dtype=dtype, count=count)
        need(len(values) == count, "Incomplete video cache")
        data[key] = [
            np.sort(values["D"][values["joint"] == j]) for j in range(len(COCO))
        ]
    return data


def leave_one_out(data, tails, path):
    need(len(data) >= 2, "Need at least two videos")
    full = estimates(data, sources=True)
    for row, t in zip(full, tails, strict=True):
        need(
            row["threshold"] == t["threshold_D"]
            and row["counts"] == t["counts"]
            and row["exceed"] == t["exceed"]
            and row["weights"] == t["weights"],
            "Source-grouped estimates do not reproduce pooled counts",
        )
        row["zeroed"] = []
    draws = []
    for excluded in data:
        reduced = estimates({v: x for v, x in data.items() if v != excluded})
        draws.extend(
            compare(a, b, excluded) for a, b in zip(full, reduced, strict=True)
        )

    report = []
    for row in full:
        stats = stability([r for r in draws if r["level"] == row["level"]])
        shares = [
            s["maximum_share"] for s in row["sources"] if s["maximum_share"] is not None
        ]
        report.append(
            dict(
                quantile=row["level"],
                minimum_sources=min(s["contributing"] for s in row["sources"]),
                maximum_share=max(shares, default=None),
                zeroed=len(row["zeroed"]),
                **stats,
            )
        )
    for item in draws:
        if item["tvd"] is not None:
            item["tvd"] = float(item["tvd"])
    save(
        path,
        dict(full=full, leave_one_out=draws, stability=report, selected_quantile=None),
    )
    return report
