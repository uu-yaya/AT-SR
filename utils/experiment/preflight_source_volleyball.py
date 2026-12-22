"""F02 的 Volleyball 合成适配器。只复用视频划分和规模常量，不访问片段清单或原包。"""

from functools import lru_cache
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from utils.readers.volleyball_inventory import EXPECTED, TEST, VALIDATION
from .preflight import digest

NAME = "volleyball-synthetic-hrnet-ball-v1"
VIDEOS = {
    "train": sorted(set(range(55)) - VALIDATION - TEST),
    "validation": sorted(VALIDATION),
    "test": sorted(TEST),
}
FIELDS = {
    "member",
    "persons",
    "joints",
    "frames",
    "xy",
    "observed",
    "occupied",
    "ball_frames",
    "ball",
}
RAW = FIELDS | {"video", "anchor"}
POLICY = {
    "prepare": (set(VIDEOS), RAW),
    "train": ({"train"}, FIELDS | {"label"}),
    "calibrate": ({"train"}, FIELDS - {"ball_frames", "ball"}),
    "validate": ({"validation"}, FIELDS),
    "predict": ({"test"}, FIELDS),
}
CLASSES = 8
# 独立留存的合成基准。实际输入不给定摘要或覆盖这些值的入口。
PINS = MappingProxyType(
    {
        (
            "train",
            "pose",
        ): "6e668e0ceacd7610f96a854af2fe21a4126a0f8aa4c8ece6bd7a1d7335bea1f9",
        (
            "train",
            "raw",
        ): "ccd587bff17089c0310394d257ffbd8afe7c742c5b3c8a5c4c0ebce83c12de5d",
        (
            "train",
            "labels",
        ): "c92cfc3a423828a1e3f16307074d99466e2616f10eca6837984a6af2a027f2fa",
        (
            "validation",
            "raw",
        ): "16311e941b4ed39e3d6b94093b1637eea080ba2a61161bc5c29cd9139578291f",
        (
            "validation",
            "labels",
        ): "6ada265bda5b4975db48ac773b63635ed4c18fac3968e41d2104ce441ab84c87",
        (
            "test",
            "raw",
        ): "4120fa65b611b1015ba99aa437731523d4a589913fadc2fe09adac5883eaba49",
        (
            "test",
            "labels",
        ): "e01c7ab1a0be01252d071341ed2a6c844eff9b4f07911211be3764f634e6c187",
        (
            "test",
            "observed",
        ): "f1937b867565460e9e99a44de29444edf7aefe8d75a8f8c5a46fbecb175f718e",
    }
)


def roster(split):
    """合成标注帧，不使用真实帧表。不同视频有相同帧号。"""
    videos = VIDEOS[split]
    count, total = EXPECTED[split]
    if len(videos) != count:
        raise ValueError(f"{split}: video count")
    n, extra = divmod(total, count)
    for i, video in enumerate(videos):
        for index in range(n + (i < extra)):
            yield video, 10000 + index * 50


def ordered_members(split):
    """评分仅复核有序匿名键，不重新生成骨架、观测态或球。"""
    pins = {
        "train": "9ea1c3b92e2747b116dfec88ced6394d1c6e2415d82cb589e111a737bae21b70",
        "validation": "28c79ec097aca6ad585a44f9d63a5921b5b029a7c27f22c01c8f1e985c48c98f",
        "test": "6198cec7d97859def4c6a1df33a5cba3efb86dc5bcd1a79954542de3072dccdb",
    }
    members = tuple(token(split, *key) for key in roster(split))
    if digest(members) != pins[split]:
        raise ValueError(f"{split}: roster version mismatch")
    return members


def token(split, video, anchor):
    """按划分、视频和标注帧绑定合成成员。"""
    return digest([NAME, split, video, anchor])


def ball_track(video, anchor):
    """合成同一成员的 41 帧球轨迹。"""
    bt = np.arange(41)
    return np.stack((53 + 2 * bt + video, 71 + bt + anchor // 50), axis=-1).astype(
        "<f4"
    )


def rows(split, *, observed_only=False, pose_only=False):
    """合成 20×12×17×2 骨架。标定以外的角色同时取得 41 帧球。"""
    t, p, j = np.indices((20, 12, 17))
    base = np.stack((100 + 2 * t + 73 * p + j, 50 + t + 4 * p + 7 * j), axis=-1).astype(
        "<f4"
    )
    for video, anchor in roster(split):
        frames = list(range(anchor - 10, anchor + 10))
        xy = base + np.array([video, anchor // 50], dtype="<f4")
        xy[:, -1] = 0
        if observed_only:
            # 专用盲测夹具，仅给出观测态。未生成正式扰动或抽样清单。
            xy[3, 0, 1] = 0
        observed = (xy != 0).any(axis=-1)
        row = dict(
            member=token(split, video, anchor),
            persons=list(range(12)),
            joints=list(range(17)),
            frames=frames,
            xy=xy,
            observed=observed,
            occupied=observed.any(axis=(0, 2)),
        )
        if not pose_only:
            row.update(
                ball_frames=list(range(anchor - 20, anchor + 21)),
                ball=ball_track(video, anchor),
            )
        if not observed_only:
            row.update(video=video, anchor=anchor)
        yield row


def private_rows(split):
    """与骨架分开生成监督，标签只供训练或验封后的评分。"""
    for i, (v, a) in enumerate(roster(split)):
        yield dict(member=token(split, v, a), label=(3 * i + v) % CLASSES)


def fingerprint(value):
    """按字段检查类型，数组同时绑定形状、精度和全部字节。"""
    if type(value) is np.ndarray:
        if value.dtype.hasobject or not value.flags.c_contiguous:
            raise ValueError("invalid synthetic tensor")
        return (value.dtype.str, value.shape, sha256(value.tobytes()).hexdigest())
    if type(value) is list and all(type(i) is int for i in value):
        return tuple(value)
    if type(value) in (int, str):
        return value
    raise ValueError("invalid synthetic field type")


@lru_cache(maxsize=None)
def reference(split, kind):
    """只缓存从独立生成器复算并核对固定摘要的字段身份，不缓存外部输入。"""
    table = (
        private_rows(split)
        if kind == "labels"
        else rows(split, observed_only=kind == "observed", pose_only=kind == "pose")
    )
    items = [{k: fingerprint(v) for k, v in row.items()} for row in table]
    if digest(items) != PINS[split, kind]:
        raise ValueError(f"{split}/{kind}: reference version mismatch")
    return tuple(MappingProxyType(item) for item in items)


def check(table, split, kind, *, fields=None):
    """核对指定分区和用途的全部有序成员，报告首个不同的字段。"""
    expected = reference(split, kind)
    if type(table) is not list or len(table) != len(expected):
        raise ValueError(f"{split}/{kind}: expected {len(expected)} ordered members")
    labels = reference(split, "labels") if fields and "label" in fields else None
    for i, (row, want) in enumerate(zip(table, expected, strict=True)):
        where = f"{split}/{kind}[{i}]"
        names = set(want) if fields is None else fields
        if type(row) is not dict or set(row) != names:
            diff = sorted(map(str, set(row) ^ names)) if type(row) is dict else ["row"]
            raise ValueError(f"{where}: invalid fields {diff}")
        for key in sorted(names):
            target = labels[i][key] if key == "label" and labels else want[key]
            try:
                actual = fingerprint(row[key])
            except ValueError as exc:
                raise ValueError(f"{where}: invalid {key}") from exc
            if actual != target:
                raise ValueError(f"{where}: changed {key}")


def verify_inventory(sources):
    """验证互斥视频、全量片段及盲测副本。"""
    partitions = sources["raw"]
    if type(partitions) is not dict or set(partitions) != set(VIDEOS):
        raise ValueError("Wrong split list")
    coverage = {}
    assigned = set()
    for split, rows in partitions.items():
        check(rows, split, "raw")
        videos = {r["video"] for r in rows}
        if assigned.intersection(videos):
            raise ValueError(f"{split}: video overlap")
        assigned.update(videos)
        coverage[split] = dict(
            videos=len(videos),
            members=len(rows),
            roster_sha256=digest([r["member"] for r in rows]),
            source_sha256=PINS[split, "raw"],
        )
    check(sources["observed"], "test", "observed")
    return dict(coverage=coverage, observed_sha256=PINS["test", "observed"])
