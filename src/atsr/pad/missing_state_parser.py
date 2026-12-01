"""Frozen 2-D COCO17 detector operating only on the supplied observations."""
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json

import numpy as np


class PADState(IntEnum):
    EMPTY_SLOT = 0
    EXPLICIT_MISSING = 1
    OBSERVED_OUTSIDE_SCOPE = 2
    OBSERVED_UNDECIDABLE = 3
    OBSERVED_NO_ALARM = 4
    OBSERVED_ALARM = 5
    NONFINITE = 6


def _index(value, size, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < size:
        raise IndexError(f"{label} 超出有效范围 0…{size-1}")
    return int(value)


@dataclass(frozen=True)
class PADParameters:
    version: str
    profile: str
    strategy: str
    target_percent: float
    threshold: float | tuple
    mode: str
    n_frames: int
    n_joints: int
    centres: tuple
    status: str

    def threshold_at(self, joint):
        j = _index(joint, self.n_joints, "关节编号")
        return self.threshold if self.strategy == "TH-G" else self.threshold[j]


@lru_cache(maxsize=3)
def get_parameters(profile="PAD-G"):
    """Read a frozen profile from the package itself; all returned fields are immutable."""
    payload = files("atsr.resources.volleyball").joinpath("parameters.json").read_bytes()
    if sha256(payload).hexdigest() != "23ad0f82d25463d5a88d6154c0f045560994c6e083f84fac5b68cb89461454b6":
        raise ValueError("PAD 1.0.0 参数与冻结文件不符")
    spec = json.loads(payload)
    if profile not in spec["profiles"]:
        raise ValueError(f"未知 PAD 参数档 {profile}")
    entry = spec["profiles"][profile]
    cutoff = np.asarray(entry["threshold"], dtype=np.float64)
    shape = () if entry["strategy"] == "TH-G" else (spec["joints"],)
    if cutoff.shape != shape or not np.isfinite(cutoff).all() or (cutoff < 0).any():
        raise ValueError("包内阈值配置无效")
    value = float(cutoff) if cutoff.ndim == 0 else tuple(cutoff.tolist())
    return PADParameters(spec["version"], profile, entry["strategy"], entry["target_percent"], value,
                         spec["score_mode"], spec["frames"], spec["joints"],
                         tuple(spec["centres_inclusive"]), entry["status"])


@dataclass(frozen=True)
class PADResult:
    parameters: PADParameters
    raw: np.ndarray
    temporary: np.ndarray
    observed: np.ndarray
    explicit_missing: np.ndarray
    nonfinite: np.ndarray
    occupied: np.ndarray
    frames: np.ndarray
    frame_in_scope: np.ndarray
    detection_domain: np.ndarray
    state: np.ndarray
    filled: np.ndarray
    gap_kind: np.ndarray
    gap_length: np.ndarray
    left_frame: np.ndarray
    right_frame: np.ndarray
    scale: np.ndarray
    scale_valid_frames: np.ndarray
    diff: np.ndarray
    can: np.ndarray
    peak: np.ndarray
    alarm: np.ndarray
    score: np.ndarray
    reason: np.ndarray
    primary_reason: np.ndarray
    reject: int
    five_frame_observed: np.ndarray
    five_frame_filled: np.ndarray
    direct_context_has_fill: np.ndarray
    motion_reference_has_fill: np.ndarray
    scale_context_has_fill: np.ndarray
    any_context_has_fill: np.ndarray

    @property
    def mode(self):
        return self.parameters.mode

    @property
    def observed_no_alarm(self):
        return self.state == PADState.OBSERVED_NO_ALARM

    @property
    def observed_undecidable(self):
        return self.state == PADState.OBSERVED_UNDECIDABLE

    @property
    def direct_five_observed(self):
        return self.five_frame_observed.all(axis=-1)

    @property
    def direct_five_has_fill(self):
        return self.five_frame_filled.any(axis=-1)

    @property
    def reject_reason(self):
        return ("accepted", "partial_observation", "invalid_scale", "nonfinite")[self.reject]

    def threshold(self, joint):
        return self.parameters.threshold_at(joint)

    def endpoint_uses(self, frame, person, joint, radius=None):
        """All actual fills using this original endpoint on the same track; optional inclusive frame radius."""
        t = _index(frame, len(self.raw), "窗口帧")
        p = _index(person, self.raw.shape[1], "球员槽")
        j = _index(joint, self.raw.shape[2], "关节编号")
        used = self.filled[:,p,j] & ((self.left_frame[:,p,j] == t) | (self.right_frame[:,p,j] == t))
        if radius is not None:
            if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer)) or radius < 0:
                raise ValueError("端点查询半径应为非负整数")
            used &= np.abs(np.arange(len(self.raw)) - t) <= radius
        return tuple(np.flatnonzero(used).tolist())

    def point(self, frame, person, joint):
        """Return one point with original frame numbering, even outside the detection range."""
        t = _index(frame, len(self.raw), "窗口帧")
        p = _index(person, self.raw.shape[1], "球员槽")
        j = _index(joint, self.raw.shape[2], "关节编号")
        loc = t, p, j
        result = dict(frame=t, person=p, joint=j, state=PADState(self.state[loc]).name,
                      occupied=bool(self.occupied[p]), observed=bool(self.observed[loc]),
                      explicit_missing=bool(self.explicit_missing[loc]), nonfinite=bool(self.nonfinite[loc]),
                      frame_in_scope=bool(self.frame_in_scope[t]), detection_domain=bool(self.detection_domain[loc]),
                      raw=self.raw[loc].copy(), temporary=self.temporary[loc].copy(), filled=bool(self.filled[loc]),
                      gap_kind=int(self.gap_kind[loc]), gap_length=int(self.gap_length[loc]),
                      left_frame=int(self.left_frame[loc]), right_frame=int(self.right_frame[loc]),
                      scale=float(self.scale[p]), mode=self.mode, profile=self.parameters.profile,
                      threshold=self.threshold(j), reject=self.reject, reject_reason=self.reject_reason,
                      target_percent=self.parameters.target_percent)
        centre = t - self.parameters.centres[0]
        for name in ("diff", "can", "peak", "alarm", "score", "reason", "primary_reason",
                     "direct_context_has_fill", "motion_reference_has_fill", "scale_context_has_fill",
                     "any_context_has_fill"):
            result[name] = getattr(self, name)[centre,p,j].item() if self.frame_in_scope[t] else None
        for key in ("five_frame_observed", "five_frame_filled"):
            result[key] = getattr(self, key)[centre,p,j].tolist() if self.frame_in_scope[t] else None
        result["alarm_if_decidable"] = result["alarm"] if result["can"] else None
        return result


def _input_mask(value, shape, name):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind != "b":
        raise ValueError(f"{name} 应为形状 {shape} 的布尔数组")
    return arr.copy()


def parse_observations(coordinates, observed, occupied, pars):
    input_array = np.asarray(coordinates)
    if (input_array.ndim != 4 or input_array.shape[0] != pars.n_frames
            or input_array.shape[2:] != (pars.n_joints, 2) or input_array.dtype.kind not in "fiu"):
        raise ValueError("输入须为单个 20 帧 COCO17 窗口，形状 (20, 球员数, 17, 2)，坐标为实数")
    raw = input_array.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        xy = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(xy).all(axis=-1)
    nonzero = np.any(xy != 0, axis=-1)
    valid = finite & nonzero
    if observed is not None:
        declared = _input_mask(observed, valid.shape, "observed")
        if np.any(declared & finite & ~nonzero):
            raise ValueError("已声明有效的观测中有 (0, 0) 缺失标记")
        valid &= declared
    present = valid.any(axis=(0,2))
    if occupied is not None:
        supplied = _input_mask(occupied, present.shape, "occupied")
        if np.any(present & ~supplied):
            raise ValueError("空球员槽中含有已声明有效的观测")
        present = supplied
    missing = finite & ~valid & present[None,:,None]
    return raw, xy, finite, valid, present, missing
