from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np

from atsr.recognizers.profiles import artifact, digest, verify
from .config import frame_offsets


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
    joint_types: np.ndarray
    ball: np.ndarray
    boxes: np.ndarray | None
    sources: dict

    def select(self, model):
        requested = self.anchor + np.asarray(frame_offsets(model))
        return indices(self.frames, requested)


class Volleyball:
    def __init__(self, exp):
        self.cfg = exp.dataset
        self.root = artifact(exp.root, self.cfg, "raw_root")
        self.tracks = None
        self.track_hash = None
        if any("boxes" in model["requires"] for model in exp.models):
            path = exp.root / self.cfg["boxes_file"]
            self.track_hash = verify(path, self.cfg["boxes_sha256"])
            with path.open("rb") as stream:
                self.tracks = pickle.load(stream, encoding="latin1")

    def read(self, name):
        video, anchor = map(int, name.split("-"))
        cfg = self.cfg
        pose, ball_file = [self.root / cfg[k].format(video=video, clip=anchor) for k in ("pose_file","ball_file")]
        with pose.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        frames = np.asarray(sorted(raw), dtype=int)
        if not np.array_equal(frames, anchor + np.asarray(frame_offsets(cfg))):
            raise ValueError(f"Original pose frame IDs differ for {name}")
        persons = np.asarray(cfg["person_ids"], dtype=int)
        # The official Volleyball track dictionary and pose matrices share row IDs.
        native_order = indices(range(len(persons)), persons)
        joints = np.zeros((len(frames),len(persons),17,3), dtype=np.float64)
        boxes = None if self.tracks is None else np.zeros((len(frames),len(persons),4), dtype=np.float64)
        for row, frame in enumerate(frames):
            arr = np.asarray(raw[frame])
            if arr.shape[1:] != (17,3) or len(arr) > len(persons):
                raise ValueError(f"Invalid person/joint layout in {name} at {frame}")
            joints[row,:len(arr)] = arr
            if boxes is not None:
                tracks = self.tracks[(video,anchor)][int(frame)]
                if tracks.shape != (len(persons),4):
                    raise ValueError(f"Track rows unavailable in {name} at {frame}")
                boxes[row] = tracks[native_order]
        joints = joints[:,native_order]
        ball_source = np.loadtxt(ball_file, dtype=np.int64, ndmin=2)
        if ball_source.shape != (cfg["ball_frame_count"],2):
            raise ValueError("Ball annotation length or width differs")
        ball_ids = anchor + cfg["ball_first_offset"] + np.arange(len(ball_source))
        ball = ball_source[indices(ball_ids, frames)]
        if not np.isfinite(joints).all() or (boxes is not None and not np.isfinite(boxes).all()):
            raise ValueError("Nonfinite native Volleyball annotations")
        return Clip(name,anchor,frames,persons,joints[...,:2],joints[...,2],ball,boxes,
                    dict(pose=digest(pose),ball=digest(ball_file),tracks=self.track_hash))


DATASETS = {"volleyball_hrnet": Volleyball}
