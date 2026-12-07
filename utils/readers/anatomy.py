"""Interpret native joint order once, before sampling, repair or recognition."""

from dataclasses import replace

import numpy as np


COCO = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


def joint_names(dataset):
    names = dataset.get("joint_names", COCO if dataset.get("layout") == "COCO17" else ())
    if len(names) != len(set(names)) or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Invalid native joint_names")
    return tuple(names)


def canonical_names(native):
    return tuple(name for name in COCO if name in native) + tuple(
        name for name in native if name not in COCO
    )


def require_joints(names, required, purpose):
    missing = set(required).difference(names)
    if missing:
        raise ValueError(f"{purpose} requires joint mapping: {', '.join(sorted(missing))}")


def normalize(clip, native):
    if not native:
        return clip
    if len(native) != clip.xy.shape[2]:
        raise ValueError(f"{clip.name}: joint_names does not match the coordinate array")
    order = [native.index(name) for name in canonical_names(native)]
    return replace(
        clip,
        xy=clip.xy[:, :, order],
        observed=clip.observed[:, :, order] if clip.observed is not None else None,
        joint_types=clip.joint_types[:, :, order] if clip.joint_types is not None else None,
    )


def torso_scales(raw, valid, names):
    """每名球员有效肩髋帧的躯干长度中位数及参与取值的帧掩码。"""
    raw = np.asarray(raw, dtype=np.float64)
    joints = [names.index(name) for name in TORSO]
    ls, rs, lh, rh = joints
    complete = valid[:, :, joints].all(axis=-1)
    with np.errstate(invalid="ignore", over="ignore"):
        shoulders = (raw[:, :, ls] + raw[:, :, rs]) * 0.5
        hips = (raw[:, :, lh] + raw[:, :, rh]) * 0.5
        lengths = np.linalg.norm(shoulders - hips, axis=-1)
    measured = complete & np.isfinite(lengths) & (lengths > 0)
    torso = np.zeros(raw.shape[1])
    for slot in np.flatnonzero(measured.any(axis=0)):
        torso[slot] = np.median(lengths[measured[:, slot], slot])
    return torso, measured
