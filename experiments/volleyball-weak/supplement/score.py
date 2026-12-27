"""WS-41 补充对照。仅在调用方核验封存和片段顺序后，对已对齐的类别数组评分。"""

import csv
from importlib import import_module
from pathlib import Path
from statistics import fmean

import numpy as np

from utils.experiment.volleyball_weak.roster import roster
from utils.experiment.volleyball_weak.runner import recognition as rec
from utils.io import need

pub = import_module("experiments.volleyball-weak.cloud.publish")
NAIVE = "Naive-Rep-W"
FULL = "AT-SR-W"


def _methods(c):
    return ("Clean-Ref" if c == "C0" else "Unrepaired", NAIVE, FULL)


def _pairs(c, y, predictions, clusters, lookup, tables):
    ds = rec._draws(c)
    direct, naive, full = _methods(c)
    by_method = {
        m: np.stack([predictions[c, d, m] for d in ds]) for m in (direct, naive, full)
    }
    for a in (direct, naive):
        pair = dict(condition=c, A=a, B=full)
        cmp = rec._compare(y, by_method[a], by_method[full], clusters)
        for i, d in enumerate(ds):
            x, z = lookup[c, d, a], lookup[c, d, full]
            pf, nf = cmp["PF"][i], cmp["NF"][i]
            need(pf - nf == z["correct"] - x["correct"], "Inconsistent flip counts")
            tables["pair_rounds"].append(
                dict(
                    **pair,
                    draw=d,
                    n=len(y),
                    A_MCA_pct=x["MCA"],
                    B_MCA_pct=z["MCA"],
                    delta_MCA_pp=cmp["delta_MCA_pp"][i],
                    PF=pf,
                    NF=nf,
                    changed=cmp["changed"][i],
                    wrong_to_different_wrong=cmp["wrong_to_different_wrong"][i],
                )
            )
        tables["pairs"].append(
            dict(
                **pair,
                rounds=len(ds),
                clips_per_round=len(y),
                mean_pp=cmp["mean_pp"],
                std_pp=cmp["std_pp"],
                CI95_low_pp=cmp["CI95_pp"][0],
                CI95_high_pp=cmp["CI95_pp"][1],
                PF_mean=fmean(cmp["PF"]),
                NF_mean=fmean(cmp["NF"]),
            )
        )


def score(
    out: Path,
    predictions: dict[tuple[str, int, str], np.ndarray],
    truth: np.ndarray,
    videos: np.ndarray,
) -> None:
    """每个入选条件须有三种方法的完整配对。C0 一轮，其他条件三轮。"""
    freeze, _ = pub.checked(pub.FROZEN / "verification.json", pub.STAMP)
    plan, _ = pub.checked(pub.FROZEN / "protocol.json", freeze["protocol_sha256"])
    keys = roster()["test"]
    videos, y = np.asarray(videos), np.asarray(truth)
    need(
        videos.dtype.kind in "iu"
        and np.array_equal(videos, [int(k.split("-")[0]) for k in keys]),
        "Wrong WS-41 test video order",
    )
    need(
        y.shape == (len(keys),)
        and y.dtype.kind in "iu"
        and np.array_equal(np.unique(y), np.arange(8)),
        "Expected all eight classes in the WS-41 test roster",
    )
    included = set()
    for c, d, m in predictions:
        if m not in ("Clean-Ref", "Unrepaired", NAIVE, FULL):
            continue
        need(
            c in plan["recognition"]
            and m in _methods(c)
            and type(d) is int
            and d in rec._draws(c),
            f"Invalid supplement version: {(c, d, m)}",
        )
        included.add(c)
    conditions = [c for c in plan["conditions"] if c in included]
    versions = [
        (c, d, m) for c in conditions for d in rec._draws(c) for m in _methods(c)
    ]
    need(versions and all(v in predictions for v in versions), "Incomplete WS-41 pairs")
    rows = [
        dict(condition=c, draw=d, method=m, **rec.metrics(y, predictions[c, d, m]))
        for c, d, m in versions
    ]
    tables = {
        k: [] for k in ("versions", "summary", "confusion", "pair_rounds", "pairs")
    }
    lookup = pub.metrics(
        dict(training=plan["training"], versions=list(map(list, versions))),
        dict(versions=rows, summary=list(rec._summary(rows))),
        tables,
    )
    # 全部方法和扰动轮次共用冻结协议的视频抽样重数。
    clusters = rec._clusters(keys, plan["controls"]["bootstrap_seed"])
    for c in conditions:
        _pairs(c, y, predictions, clusters, lookup, tables)

    paths = [out / f"{name}.csv" for name in tables]
    need(out.is_dir() and not out.is_symlink(), "Invalid supplement folder")
    need(not any(p.exists() or p.is_symlink() for p in paths), "Output already exists")
    for path, records in zip(paths, tables.values(), strict=True):
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(records[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
