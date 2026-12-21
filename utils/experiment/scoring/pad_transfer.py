"""阶段 B 的跨划分核对。按视频先归并整数，再对有效轮等权。"""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from utils.io import need

from ..inputs.acceptance import compare
from . import pad_training
from .detection import aggregate_detection_metrics
from .pad_metrics import percent, series


def population(rows, rule):
    metrics = aggregate_detection_metrics(r["metrics"][rule] for r in rows)
    return {k: metrics[k] for k in ("cov", "uar")}


def grouped(rows):
    videos = defaultdict(list)
    for row in rows:
        videos[row["video"]].append(row)
    return videos


def roster(rows):
    entries = {(r["source_id"], r["video"]) for r in rows}
    need(
        len(entries) == len(rows) == len({r["source_id"] for r in rows}) > 0,
        "Missing or repeated member",
    )
    return entries


def video_report(train, clean, offset, split):
    need(train and clean and split in ("validation", "test"), "Missing clean records")
    # 两个策略只改变报警阈值，不能从汇总数反推每个片段是否配对。
    for label, records in (
        ("train C0", train),
        ("target C0", clean),
        ("target C4", offset),
    ):
        for i, item in enumerate(records):
            metrics = item["metrics"]
            for metric in ("cov", "rec", "uar"):
                compare(
                    f"{label}[{i}] {metric} denominator (J vs G)",
                    metrics["J"][metric]["denominator"],
                    metrics["G"][metric]["denominator"],
                )
    expected = roster(clean)
    need(
        all(m["draw"] is None and m["seed"] is None for m in clean),
        "C0 must be unperturbed",
    )
    draws = defaultdict(list)
    for row in offset:
        draws[row["draw"]].append(row)
    if offset:
        need(set(draws) == {1, 2, 3}, "Missing C4 draw")
        for d, items in draws.items():
            need(roster(items) == expected, f"Wrong C4 roster at draw {d}")
            seeds = {r["seed"] for r in items}
            need(len(seeds) == 1 and None not in seeds, f"Wrong C4 seed at draw {d}")
    source = grouped(train)
    target = grouped(clean)
    by_draw = {d: grouped(rows) for d, rows in draws.items()}
    report = {}
    for rule in ("G", "J"):
        base = population(train, rule)
        current = population(clean, rule)
        a, b = percent(base["uar"]), percent(current["uar"])
        videos = []
        valid_means = []
        for v, rows in sorted(target.items()):
            rounds = []
            values = []
            for d in sorted(draws):
                items = by_draw[d][v]
                rec = aggregate_detection_metrics(m["metrics"][rule] for m in items)[
                    "rec"
                ]
                values.append(percent(rec))
                rounds.append(dict(draw=d, seed=items[0]["seed"], rec=rec))
            summary = series(values) if offset else None
            defined = [x for x in values if x is not None]
            if defined:
                valid_means.append(mean(defined))
            videos.append(
                dict(video=v, C0=population(rows, rule), C4=rounds, rec_pct=summary)
            )
        # 测试图的分母固定为 16。验证集的八个视频仅供工程核对。
        n = 16 if split == "test" else len(target)
        complete = split == "test" and len(videos) == len(valid_means) == n
        stats: dict[str, float | None] = dict(mean=None, sd=None, min=None, max=None)
        if complete:
            stats = dict(
                mean=float(mean(valid_means)),
                sd=stdev(valid_means),
                min=float(min(valid_means)),
                max=float(max(valid_means)),
            )
        report[rule] = dict(
            train=base,
            train_videos=[
                dict(video=v, **population(rows, rule))
                for v, rows in sorted(source.items())
            ],
            target=current,
            uar_minus_train_pp=float(b - a)
            if a is not None and b is not None
            else None,
            videos=videos,
            pooled=[
                dict(
                    draw=d,
                    rec=aggregate_detection_metrics(
                        m["metrics"][rule] for m in draws[d]
                    )["rec"],
                )
                for d in sorted(draws)
            ],
            valid_videos=f"{len(valid_means)}/{n}" if offset else None,
            upper_reference_pct=stats["mean"],
            between_videos_pct=stats,
            lower_reference_pct=float(a) if a is not None else None,
        )
    return report


def export(results, rec, spec):
    members = results["members"]
    clean = [m for m in members if m["condition"] == "C0"]
    offset = [m for m in members if m["condition"] == "C4"]
    need(clean and ("C4" not in spec["conditions"] or offset), "Missing transfer input")
    policy = rec["decisions"]["G"]["policy"]
    training: dict = {}
    rec["training"] = training
    doc, ref, train, rates = pad_training.evaluate(
        Path(policy["calibration_run"]), training, policy
    )
    compare("global threshold", ref["threshold"], policy["threshold"])
    compare("training roster", doc["public_sha256"], policy["training"])
    data = video_report(train, clean, offset, spec["split"])
    for k in ("cov", "uar"):
        compare("training " + k, rates[k], data["G"]["train"][k])
    for rule, report in data.items():
        rows = {
            r["draw"]: r["metrics"][rule]["rec"]
            for r in results["rounds"]
            if r["condition"] == "C4"
        }
        compare("D3 draws", sorted(rows), [r["draw"] for r in report["pooled"]])
        for r in report["pooled"]:
            compare("D3 pooled counts", rows[r["draw"]], r["rec"])
    return dict(
        **data,
        split=spec["split"],
        scope=spec["scope"],
        calibration=training["seal"],
        threshold=ref["threshold"],
        strategy="G",
        training_members=train,
    )
