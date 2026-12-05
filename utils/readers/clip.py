from dataclasses import dataclass

import numpy as np


def frame_offsets(spec):
    start, stop = spec["frame_offsets"]
    stride = spec.get("stride", 1)
    if not all(type(v) is int for v in (start, stop, stride)) or stride < 1 or start >= stop:
        raise ValueError("Invalid half-open frame range")
    return list(range(start, stop, stride))


def indices(source, requested):
    source, requested = list(source), list(requested)
    positions = {v: i for i, v in enumerate(source)}
    if len(source) != len(positions) or len(requested) != len(set(requested)):
        raise ValueError("Ambiguous frame or track identifier")
    if not set(requested) <= positions.keys():
        raise ValueError("Requested frame or track is missing")
    return np.asarray([positions[v] for v in requested], dtype=np.intp)


@dataclass(frozen=True)
class Clip:
    name: str
    anchor: int
    frames: np.ndarray
    persons: np.ndarray
    xy: np.ndarray
    joint_types: np.ndarray | None
    ball: np.ndarray | None
    boxes: np.ndarray | None
    sources: dict
    observed: np.ndarray | None = None
    occupied: np.ndarray | None = None

    def select(self, model):
        requested = self.anchor + np.asarray(frame_offsets(model))
        return indices(self.frames, requested)
