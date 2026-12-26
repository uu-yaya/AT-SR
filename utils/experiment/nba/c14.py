"""NBA 整窗部位持续缺失及实验 3.2 的标量分母。"""

from types import SimpleNamespace

import numpy as np

from mpgcn.dataset.atsr_feeders.nba import nba_graph
from mpgcn.dataset.atsr_feeders.nba_rmfm import (
    HUMAN_SHAPE,
    STREAM_SHAPE,
    dependency_mask,
)
from utils.experiment.inputs.build import fingerprint
from utils.experiment.inputs.whole_window import LIMIT, whole_window
from utils.experiment.inputs.manifests import PART_JOINTS, PART_NAMES
from utils.io import need

SEEDS = (656422696, 1670989958, 1479325634)
VERSION = "atsr-nba-native72-20261226-v1"


def prepare(xy, visible, *, split, sample_id, draw):
    """C14 的 purpose 独立于 C1–C13。返回观测及单独保存的评分清单。"""
    need(
        split in ("validation", "test") and type(draw) is int and draw in (1, 2, 3),
        "Invalid C14 split or draw",
    )
    video, anchor = sample_id.split("-")
    need(video.isdigit() and anchor.isdigit(), "Invalid NBA sample")
    xy, visible = np.asarray(xy), np.asarray(visible)
    need(
        xy.shape == (*HUMAN_SHAPE, 2)
        and visible.shape == HUMAN_SHAPE
        and np.isfinite(xy).all()
        and np.isfinite(visible).all(),
        "Invalid C14 source",
    )
    obs = (xy != 0).any(-1)
    slots = obs.any((0, 2))
    key = dict(
        protocol=VERSION,
        data="nba-native-72-v1",
        split=split,
        video=video,
        anchor=int(anchor),
        draw=draw,
        purpose="Part-72f",
    )
    manifest, mask = whole_window(
        SimpleNamespace(observed=obs, occupied=slots), key, SEEDS[draw - 1]
    )
    # 完整保留每次尝试。逐点索引可由最终组合及原观测重建。
    del manifest["added"]
    target, v = xy.copy(), visible.copy()
    target[mask], v[mask] = 0, 0
    return target, v, mask, manifest


def verify_mask(xy, mask, record):
    obs = np.any(xy != 0, axis=-1)
    slots = np.flatnonzero(obs.any((0, 2))).tolist()
    attempts = record["attempts"]
    draw = record["draw"]
    need(
        type(draw) is int
        and draw in (1, 2, 3)
        and record["protocol"] == VERSION
        and record["data"] == "nba-native-72-v1"
        and record["split"] in ("validation", "test")
        and record["seed"] == SEEDS[draw - 1]
        and record["observations"] == obs.sum()
        and record["skipped"] is (not slots)
        and len(attempts) <= LIMIT
        and record["retries"] == max(0, len(attempts) - 1),
        "Invalid C14 metadata",
    )
    need(
        record["slots"] == slots
        and record["purpose"] == "Part-72f"
        and len(attempts) == record["attempt_count"]
        and bool(attempts) == bool(slots)
        and record["regions"] == (attempts[-1]["regions"] if slots else []),
        "C14 manifest mismatch",
    )
    expected = np.zeros_like(obs)
    for k, attempt in enumerate(attempts, 1):
        expected.fill(False)
        pairs = set()
        for part in attempt["regions"]:
            p = part["slot"]
            joints = PART_JOINTS[PART_NAMES.index(part["part"])]
            pairs.add((p, part["part"]))
            need(
                p in slots
                and part["start"] == 0
                and part["length"] == 72
                and part["added"] == obs[:, p, joints].sum(),
                "Invalid region",
            )
            expected[:, p, joints] = obs[:, p, joints]
        lost = [p for p in slots if not (obs[:, p] & ~expected[:, p]).any()]
        need(
            len(pairs) == len(attempt["regions"]) == len(slots)
            and k == attempt["attempt"]
            and lost == attempt["lost"]
            and bool(lost) == (k < len(attempts)),
            "Invalid C14 redraw",
        )
    need(
        mask.dtype == np.bool_ and np.array_equal(mask, expected), "C14 point mismatch"
    )
    restored = dict(record, added=np.argwhere(expected.transpose(1, 2, 0)).tolist())
    identity = restored.pop("miss_id")
    need(fingerprint(restored) == identity, "C14 fingerprint mismatch")


def _groups():
    for stream, names in enumerate(
        (
            ("absolute", "relative"),
            ("step1", "step2"),
            ("vector", "angle"),
            ("step1", "step2"),
        )
    ):
        for k, name in enumerate(names):
            prefix = "JVBM"[stream] + "_" + name
            start = 3 * k
            if name == "angle":
                yield prefix, "rad", stream, slice(3, 6)
            else:
                yield prefix + "_xy", "px", stream, slice(start, start + 2)
                yield prefix + "_v", "score", stream, slice(start + 2, start + 3)


GROUPS = tuple(_groups())
COLUMNS = ("defined", "dependent", "changed", "eligible", "sum_abs_pre", "sum_abs_post")


def scope(occupied, original, objects, artificial_remaining):
    """节点的第 0 位表示依赖未恢复的人工缺失，第 1 位表示缺少原始参照。

    只在使用物体的时间位置要求其原始坐标和置信度有效。不能要求填补成功。
    """
    flags = np.zeros((72, 12, 19), dtype=np.uint8)
    flags[:, :, :17] = artificial_remaining.astype("u1") | (
        (~original).astype("u1") << 1
    )
    ok = (
        np.isfinite(objects).all(-1)
        & np.any(objects[:, :, :2] != 0, axis=-1)
        & (objects[:, :, 2] > 0)
    )
    flags[:, :, 17:] = (~ok[:, None, :]).astype("u1") << 1
    x = flags.reshape(72, 228)
    graph = nba_graph()
    bone = x | x[:, graph.connect_joint]
    paths = np.full((4, 2, 72, 228), 2, dtype="u1")
    paths[0, 0], paths[0, 1] = x, x | x[:, graph.center]
    paths[2] = bone
    for k in (1, 2):
        paths[1, k - 1, :70] = x[:70] | x[k : 70 + k]
        paths[3, k - 1, :70] = bone[:70] | bone[k : 70 + k]
    defined = np.broadcast_to(np.repeat(occupied, 19), (4, 72, 228)).copy()
    defined[[1, 3], 70:] = False
    return defined, paths


def counts(xy, objects, artificial, remaining, clean, pre, post):
    """同一批分量比较 pre、post。依赖范围包括原生缺失，MAE 仅用可比的人工缺失。"""
    original = (xy != 0).any(-1)
    occupied = original.any((0, 2))
    need(
        all(a.shape == STREAM_SHAPE for a in (clean, pre, post)),
        "Invalid feature shapes",
    )
    need(
        remaining.dtype == artificial.dtype == np.bool_
        and remaining.shape == artificial.shape == HUMAN_SHAPE
        and not (artificial & ~original).any()
        and not remaining[:, ~occupied].any(),
        "Invalid missing masks",
    )
    defined, paths = scope(occupied, original, objects, artificial & remaining)
    graph = nba_graph()
    dep = dependency_mask(remaining, graph.center, graph.connect_joint)[..., 0]
    a, b, c = pre[..., 0], post[..., 0], clean[..., 0]
    expected = a.copy()
    expected[dep] = 0.0
    expected[2, 3:][dep[2, 3:]] = np.pi / 2
    need(
        np.array_equal(expected, b) and not dep[[1, 3], :, 70:].any(),
        "RMFM mask mismatch",
    )
    need(
        not a[[1, 3], :, 70:].any() and not b[[1, 3], :, 70:].any(),
        "Nonzero padded differences",
    )
    changed = np.abs(b - a) > 1e-6
    rows = []
    for name, unit, stream, channels in GROUPS:
        q = (stream, channels)
        domain = defined[stream]
        hit = paths[stream, channels.start // 3]
        # 验证独立的依赖传播与屏蔽代码逐标量一致，包括未发生数值变化的分量。
        whole = np.broadcast_to(domain, a[q].shape)
        need(
            not (dep[q] & ~whole).any() and not (((hit & 1) > 0) & ~dep[q]).any(),
            "Dependency domain mismatch",
        )
        valid = (
            whole
            & (hit == 1)
            & np.isfinite(a[q])
            & np.isfinite(b[q])
            & np.isfinite(c[q])
        )
        ref = c[q][valid]
        rows.append(
            (
                whole.sum(),
                dep[q].sum(),
                changed[q].sum(),
                len(ref),
                np.abs(a[q][valid] - ref).sum(),
                np.abs(b[q][valid] - ref).sum(),
            )
        )
    return np.array(rows, dtype=np.float64)


def summarize(totals):
    out = {}
    for (name, unit, *_), row in zip(GROUPS, totals, strict=True):
        rec = dict(zip(COLUMNS, map(int, row[:4])))
        n = rec["eligible"]
        rec.update(
            unit=unit,
            sum_abs_pre=float(row[4]),
            sum_abs_post=float(row[5]),
            mae_pre=float(row[4] / n) if n else None,
            mae_post=float(row[5] / n) if n else None,
            delta=float((row[5] - row[4]) / n) if n else None,
        )
        out[name] = rec
    return out
