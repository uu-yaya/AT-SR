"""弱监督排球训练集原生观测统计。跟踪编号只用于分层，不影响坐标或抽样权重。"""

from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from utils.experiment.inputs.population import detail_arrays
from utils.experiment.inputs.weight_evidence import LEVELS, rates, thresholds
from utils.io import need, observed, save
from utils.readers.anatomy import COCO
from .stability import by_video, leave_one_out


_GROUPS = ("same", "changed", "unclear")
_RECORD = np.dtype([("D", "<f8"), ("joint", "u1"), ("group", "u1")])


def _n(mask):
    return int(np.count_nonzero(mask))


def _measure(pose, ids, ambiguous):
    pose, ids, ambiguous = map(np.asarray, (pose, ids, ambiguous))
    need(
        pose.shape in ((20, 12, 17, 3), (41, 12, 17, 3))
        and pose.dtype.kind in "fiu"
        and np.isfinite(pose).all()
        and ((pose[..., 2] >= 0) & (pose[..., 2] <= 1)).all(),
        "Expected a finite 20/41-frame xyv clip with visibility in [0, 1]",
    )
    need(
        ids.shape == pose.shape[:2]
        and ids.dtype.kind in "iu"
        and (ids >= -1).all()
        and ambiguous.shape == (len(pose),)
        and ambiguous.dtype == bool,
        "Invalid slot IDs or ambiguous frame flags",
    )

    xy = pose[..., :2]
    valid = observed(xy)
    occupied = valid.any(axis=(0, 2))
    missing = occupied[None, :, None] & ~valid
    points = valid.sum(axis=2)
    blank = (points == 0) & occupied
    detail = detail_arrays(xy, valid, COCO)
    scale = detail["scale"]
    t, m, j = np.nonzero(detail["estimate"])
    # 两侧各留两帧。D 的分母只要求 L > 0，偏移候选 E 另要求 L >= 5。
    d = np.empty(len(t), dtype=_RECORD)
    d["D"] = detail["D"][t, m, j]
    d["joint"] = j

    # 相邻编号按槽位对计，三帧分层按已纳入的关节中心计。
    known = (ids >= 0) & ~ambiguous[:, None]
    pairs = known[:-1] & known[1:]
    reliable = known[t - 1, m] & known[t, m] & known[t + 1, m]
    same = (ids[t - 1, m] == ids[t, m]) & (ids[t, m] == ids[t + 1, m])
    d["group"] = np.where(reliable, ~same, 2)
    row = dict(
        slots_empty=_n(~occupied),
        slots_observed=_n(occupied),
        slots_full=_n(valid.all(axis=(0, 2))),
        observed=_n(valid),
        native=_n(missing),
        blank_frames_in_occupied_slots=_n(blank),
        partially_observed_slot_frames=_n((points > 0) & (points < 17)),
        native_in_partial_slot_frames=_n(missing) - 17 * _n(blank),
        zero_visibility_observed=_n(valid & (pose[..., 2] == 0)),
        scale_unavailable=_n(occupied & (scale <= 0)),
        scale_positive=_n(scale > 0),
        scale_below5_positive=_n((scale > 0) & (scale < 5)),
        scale_at_least5=_n(scale >= 5),
        scale_measured_frames=_n(detail["measured"]),
        centers_h=_n(detail["H"]),
        centers_t=_n(detail["T"]),
        centers_d=len(d),
        centers_e=_n(detail["E"]),
        zero_deviation=_n(d["D"] == 0),
        observed_adjacent_pairs=_n(detail["pairs"]),
        reliable_adjacent_pairs=_n(pairs),
        changed_id_pairs=_n(pairs & (ids[:-1] != ids[1:])),
        ambiguous_frames=_n(ambiguous),
        empty_slot_frames=_n(ids < 0),
        **{"three_" + name: _n(d["group"] == i) for i, name in enumerate(_GROUPS)},
    )
    return row, scale[scale > 0], d


def summarize_clip(pose, ids, ambiguous) -> dict:
    """返回可逐列相加的单片段计数，不改写输入，也不按可见度删点。"""
    return _measure(pose, ids, ambiguous)[0]


def _quantiles(values, probes):
    # 传入的数组只作分位数计算，可以就地重排。
    result = (
        np.percentile(values, probes, method="linear", overwrite_input=True).tolist()
        if len(values)
        else [None] * len(probes)
    )
    return {f"p{p}": v for p, v in zip(probes, result, strict=True)}


def _distributions(records, work, counts):
    """按身份分块暂存一份连续 D，只对临时副本做原地分位数选择。"""
    n = counts["centers_d"]
    pool = np.memmap(work, dtype="float64", mode="w+", shape=(n,)) if n else np.empty(0)
    sizes = [counts["three_" + name] for name in _GROUPS]
    need(sum(sizes) == n, "ID strata do not cover all eligible centers")
    groups = np.split(pool, np.cumsum(sizes[:-1]))
    positions = [0] * len(groups)
    while len(block := np.fromfile(records, dtype=_RECORD, count=262144)):
        for i, dest in enumerate(groups):
            values = block["D"][block["group"] == i]
            pos = positions[i]
            dest[pos : pos + len(values)] = values
            positions[i] += len(values)
    need(positions == sizes, "Incomplete training deviation cache")
    strata = [
        dict(category=name, n=len(group), **_quantiles(group, (50, 95, 99)))
        for name, group in zip(_GROUPS, groups, strict=True)
    ]
    overall = dict(
        n=n,
        zero=counts["zero_deviation"],
        **_quantiles(pool, (0, 25, 50, 75, 90, 95, 99, 100)),
    )
    return overall, strata, thresholds(pool)


def _tails(records, clips, strata, limits):
    # 先合并分母，再用同一批训练中心的全局阈值计数。相等的值不算超阈。
    total = np.zeros(len(COCO), dtype=np.int64)
    above = np.zeros((len(LEVELS), len(COCO)), dtype=np.int64)
    by_id = np.zeros((len(LEVELS), len(_GROUPS)), dtype=np.int64)
    for row in clips:
        d = np.fromfile(records, dtype=_RECORD, count=row["centers_d"])
        need(len(d) == row["centers_d"], "Missing clip deviations")
        total += np.bincount(d["joint"], minlength=len(COCO))
        for k, level in enumerate(LEVELS):
            selected = d[d["D"] > limits[k]] if len(d) else d
            row[level] = len(selected)
            above[k] += np.bincount(selected["joint"], minlength=len(COCO))
            by_id[k] += np.bincount(selected["group"], minlength=len(_GROUPS))

    tails, weights = [], []
    for k, level in enumerate(LEVELS):
        info = rates(total.tolist(), above[k].tolist())
        if not info["n"]:
            info["reason"] = "no_centers"
        hits = info["total"]
        identity = dict(zip(_GROUPS, by_id[k].tolist(), strict=True))
        need(hits == sum(identity.values()), "Inconsistent identity counts")
        for s in strata:
            s[level] = identity[s["category"]]
        tails.append(
            dict(
                quantile=level,
                threshold_D=limits[k],
                above=hits,
                clips=sum(row[level] > 0 for row in clips),
                **identity,
                changed_share_pct=100 * identity["changed"] / hits if hits else None,
                **info,
            )
        )
        for j, name in enumerate(COCO):
            weights.append(
                dict(
                    quantile=level,
                    joint=j,
                    name=name,
                    centers=info["counts"][j],
                    above=info["exceed"][j],
                    frequency=info["frequencies"][j],
                    weight=info["weights"][j] if info["weights"] is not None else None,
                    reason=info["reason"],
                )
            )
    return tails, weights


def _csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(samples, out_dir: Path, *, check_stability=False) -> dict:
    """一次遍历调用方限定的训练名册，按同一窗口汇总。目录必须为新目录。

    每项为 (sample_id, pose, ids, ambiguous)。只保留统计和六档候选权重，
    不选档、不冻结。工作区暂存每个有效中心 10 字节记录及 8 字节分位数副本。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    seen, clips, scales, counts = set(), [], [], Counter()
    with TemporaryDirectory(dir=out_dir) as tmp:
        folder = Path(tmp)
        with (folder / "centers.bin").open("w+b") as records:
            for sample_id, pose, ids, ambiguous in samples:
                need(
                    isinstance(sample_id, str)
                    and sample_id.strip()
                    and sample_id not in seen,
                    f"Invalid or duplicate sample ID: {sample_id!r}",
                )
                row, scale, d = _measure(pose, ids, ambiguous)
                if not clips:
                    frames = len(pose)
                need(len(pose) == frames, "Cannot pool different window lengths")
                seen.add(sample_id)
                clips.append(dict(sample_id=sample_id, **row))
                counts.update(row)
                scales.extend(scale.tolist())
                d.tofile(records)
            need(bool(clips), "Empty training roster")
            records.seek(0)
            overall, strata, limits = _distributions(records, folder / "D.bin", counts)
            records.seek(0)
            tails, weights = _tails(records, clips, strata, limits)
            stability = None
            if check_stability:
                stability = leave_one_out(
                    by_video(records, _RECORD, clips),
                    tails,
                    out_dir / "leave_one_out.json",
                )

    summary = dict(
        scope="train",
        clips=len(clips),
        frames_per_clip=frames,
        frames=len(clips) * frames,
        counts=dict(counts),
        D=overall,
        scale_px=_quantiles(np.asarray(scales), (0, 1, 5, 25, 50, 75, 95, 99, 100)),
        identity_diagnostic=strata,
        tail_quantiles=tails,
        stability=stability,
        selected_quantile=None,
    )
    _csv(out_dir / "clip_summary.csv", clips)
    _csv(out_dir / "deviation_by_id.csv", strata)
    _csv(
        out_dir / "deviation_tails.csv",
        [
            {
                k: v
                for k, v in t.items()
                if k
                not in (
                    "counts",
                    "exceed",
                    "frequencies",
                    "weights",
                    "composition",
                    "missing_joints",
                )
            }
            for t in tails
        ],
    )
    _csv(out_dir / "joint_weights.csv", weights)
    save(out_dir / "summary.json", summary)
    return summary
