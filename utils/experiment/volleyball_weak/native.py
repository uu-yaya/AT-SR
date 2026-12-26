"""弱监督排球原生 41 帧和共同 20 帧。调用方从获准的名册传入片段编号。"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from mpgcn.reader.pose_reassign import read_pose_tracking
from utils.io import need
from .roster import checked


FRAMES = 41
COMMON = slice(10, 30)  # 标注帧对应索引 20，即相对帧号 -10 至 +9。


@dataclass(frozen=True)
class NativeClip:
    """槽位索引不代表人物身份。ids 保留原生分配结果，ambiguous 仅供事后分层。"""

    pose: np.ndarray  # [T, 12, 17, 3]，x、y、visible，排球识别取前两通道
    ids: np.ndarray  # [T, 12]，空槽为 -1
    ambiguous: np.ndarray  # [T]，原始检测中有缺失或重复的跟踪 ID
    ball: np.ndarray  # [T, 2]，原始排球坐标
    _detections: tuple = field(default=(), repr=False)


def _read_frame(path, content):
    people = json.loads(content)
    need(isinstance(people, list), f"Expected a list of detections: {path}")
    if not people:
        return people, False
    ids = set()
    for person in people:
        need(isinstance(person, dict), f"Invalid detection: {path}")
        if "track_id" in person:
            track = person["track_id"]
            need(
                type(track) is int and 0 <= track <= np.iinfo(np.int64).max,
                f"Invalid track ID: {path}",
            )
            ids.add(track)
        confidence = person.get("confidence")
        need(
            type(confidence) in (int, float) and 0 <= confidence <= 1,
            f"Invalid person confidence: {path}",
        )
    # 在筛选 12 个槽位前核验全部检测，低置信度或 ID 不明确的检测不另行删除。
    try:
        points = np.asarray(
            [[p["keypoints"][k] for k in ("x", "y", "visible")] for p in people]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid keypoints: {path}") from exc
    need(
        points.shape == (len(people), 3, 17)
        and points.dtype.kind in "iuf"
        and np.isfinite(points).all()
        and (points[:, 2] >= 0).all()
        and (points[:, 2] <= 1).all(),
        f"Invalid keypoints: {path}",
    )
    return people, len(ids) != len(people)


def _assign(frames):
    pose, tracks = read_pose_tracking(frames, T=len(frames), M=12, V=17, C=3)
    ids = np.asarray(tracks, dtype=np.int64)
    need(
        pose.shape == (len(frames), 12, 17, 3)
        and np.isfinite(pose).all()
        and ids.shape == (len(frames), 12),
        "Invalid MP-GCN pose assignment",
    )
    return pose, ids


def read_clip(root: Path, video: str, clip: str, *, hashes=None) -> NativeClip:
    """只读取一个片段的 joints 和 volleyball_ball_annotation，不读取类别标签。"""
    need(
        all(
            isinstance(s, str) and s.isascii() and s.isdecimal() for s in (video, clip)
        ),
        "Expected decimal video and clip IDs",
    )
    folder = root / "joints" / video / clip
    names = [f"{i:06d}" for i in range(FRAMES)]
    need(
        sorted(f.name for f in folder.iterdir()) == names,
        f"Expected frames 000000 through 000040: {folder}",
    )

    def content(path):
        if hashes is None:
            return path.read_bytes()
        return checked(root, str(path.relative_to(root)), hashes)

    frames, ambiguous = zip(
        *(_read_frame(folder / n, content(folder / n)) for n in names)
    )
    path = root / "volleyball_ball_annotation" / video / f"{clip}.txt"
    lines = content(path).decode("utf-8").splitlines()
    need(
        len(lines) == FRAMES and all(len(line.split()) == 2 for line in lines),
        f"Expected 41 pairs of ball coordinates: {path}",
    )
    ball = np.array([list(map(int, line.split())) for line in lines], dtype=np.float64)
    pose, ids = _assign(frames)
    return NativeClip(pose, ids, np.asarray(ambiguous, dtype=bool), ball, frames)


def window(clip: NativeClip, *, reassign: bool = False) -> NativeClip:
    """WS-20 默认从原生分配结果截取。敏感性检查只用窗内检测重算分配，保留上游 ID。"""
    need(len(clip.pose) == FRAMES, "Expected a native 41-frame clip")
    if reassign:
        need(len(clip._detections) == FRAMES, "Reassignment requires raw detections")
        pose, ids = _assign(clip._detections[COMMON])
    else:
        pose, ids = clip.pose[COMMON].copy(), clip.ids[COMMON].copy()
    return NativeClip(
        pose, ids, clip.ambiguous[COMMON].copy(), clip.ball[COMMON].copy()
    )
