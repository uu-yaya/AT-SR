from dataclasses import dataclass
import pickle

import numpy as np

from atsr.recognizers.profiles import artifact, digest, verify
from .config import frame_offsets


def native_pose(path, expected_frames, people):
    with path.open("rb") as stream:
        raw = pickle.load(stream, encoding="latin1")
    frames = np.asarray(sorted(raw), dtype=int)
    if not np.array_equal(frames, expected_frames):
        raise ValueError(f"Original pose frame IDs differ: {path}")
    joints = np.zeros((len(frames), people, 17, 3), dtype=np.float64)
    for row, frame in enumerate(frames):
        values = np.asarray(raw[frame])
        if values.shape[1:] != (17, 3) or len(values) > people or not np.isfinite(values).all():
            raise ValueError(f"Invalid native observations: {path}, frame {frame}")
        joints[row, : len(values)] = values
    return frames, joints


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
    xy: np.ndarray | None
    joint_types: np.ndarray | None
    ball: np.ndarray
    boxes: np.ndarray | None
    sources: dict

    def select(self, model):
        requested = self.anchor + np.asarray(frame_offsets(model))
        return indices(self.frames, requested)


class Volleyball:
    def __init__(self, exp, *, with_boxes=False):
        self.cfg = exp.dataset
        self.root = artifact(exp.root, self.cfg, "raw_root")
        self.tracks = None
        self.track_hash = None
        if with_boxes or any("boxes" in model["requires"] for model in exp.models):
            path = self.root / self.cfg["boxes_file"]
            self.track_hash = verify(path, self.cfg["boxes_sha256"])

    def source_paths(self, name):
        video, anchor = map(int, name.split("-"))
        return {
            key: self.root / self.cfg[key + "_file"].format(video=video, clip=anchor)
            for key in ("pose", "ball")
        }

    def source_hashes(self, name):
        return {**{k: digest(p) for k, p in self.source_paths(name).items()}, "tracks": self.track_hash}

    def read(self, name):
        video, anchor = map(int, name.split("-"))
        cfg = self.cfg
        paths = self.source_paths(name)
        pose, ball_file = paths["pose"], paths["ball"]
        expected = anchor + np.asarray(frame_offsets(cfg))
        persons = np.asarray(cfg["person_ids"], dtype=int)
        native_order = indices(range(len(persons)), persons)
        frames, joints = native_pose(pose, expected, len(persons))
        xy = joints[..., :2][:, native_order]
        types = joints[..., 2][:, native_order]
        sources = {"pose": digest(pose)}
        boxes = None
        if self.track_hash is not None:
            if self.tracks is None:
                with (self.root / cfg["boxes_file"]).open("rb") as stream:
                    self.tracks = pickle.load(stream, encoding="latin1")
            boxes = np.empty((len(frames), len(persons), 4), dtype=np.float64)
            for row, frame in enumerate(frames):
                tracks = self.tracks[(video, anchor)][int(frame)]
                if tracks.shape != (len(persons), 4):
                    raise ValueError(f"Track rows unavailable in {name} at {frame}")
                boxes[row] = tracks[native_order]
        ball_source = np.loadtxt(ball_file, dtype=np.int64, ndmin=2)
        if ball_source.shape != (cfg["ball_frame_count"], 2):
            raise ValueError("Ball annotation length or width differs")
        ball_ids = anchor + cfg["ball_first_offset"] + np.arange(len(ball_source))
        ball = ball_source[indices(ball_ids, frames)]
        if boxes is not None and not np.isfinite(boxes).all():
            raise ValueError("Nonfinite native Volleyball annotations")
        sources.update(ball=digest(ball_file), tracks=self.track_hash)
        return Clip(name, anchor, frames, persons, xy, types, ball, boxes, sources)


DATASETS = {"volleyball_hrnet": Volleyball}
