from dataclasses import dataclass
from pathlib import Path
import pickle

import numpy as np

from atsr.recognizers.profiles import artifact, digest, verify
from .config import frame_offsets
from .pose_metadata import native_pose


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
    def __init__(self, exp):
        self.cfg = exp.dataset
        self.root = artifact(exp.root, self.cfg, "raw_root")
        self.metadata_root = artifact(exp.root, {"metadata": self.cfg.get("joint_metadata_root", "data/volleyball/derived/joint_types"),
                                                "metadata_env": "ATSR_VOLLEYBALL_JOINT_METADATA"}, "metadata")
        self.with_xy = any(v["source"] in {"clean", "generated"} for v in exp.spec["perturbations"])
        self.need_types = any("joint_types" in model["requires"] for model in exp.models)
        self.tracks = None
        self.track_hash = None
        if any("boxes" in model["requires"] for model in exp.models):
            path = exp.root / self.cfg["boxes_file"]
            self.track_hash = verify(path, self.cfg["boxes_sha256"])
            with path.open("rb") as stream:
                self.tracks = pickle.load(stream, encoding="latin1")

    def read(self, name, *, with_xy=None):
        video, anchor = map(int, name.split("-"))
        cfg = self.cfg
        pose, ball_file = [self.root / cfg[k].format(video=video, clip=anchor) for k in ("pose_file","ball_file")]
        expected = anchor + np.asarray(frame_offsets(cfg))
        persons = np.asarray(cfg["person_ids"], dtype=int)
        native_order = indices(range(len(persons)), persons)
        if with_xy is None:
            with_xy = self.with_xy
        if with_xy:
            frames, joints = native_pose(pose, expected, len(persons))
            xy = joints[..., :2][:, native_order]
            types = joints[..., 2][:, native_order]
            sources = {"pose": digest(pose)}
        else:
            metadata = self.metadata_root / str(video) / f"{anchor}.npz"
            with np.load(metadata, allow_pickle=False) as archive:
                if set(archive.files) != {"frames", "joint_types"}:
                    raise ValueError(f"Unexpected joint metadata: {metadata}")
                frames = archive["frames"]
                types = archive["joint_types"] if self.need_types else None
            if not np.array_equal(frames, expected):
                raise ValueError(f"Invalid frames for {name}")
            if types is not None:
                if types.shape != (len(expected), len(persons), 17) or not np.isfinite(types).all():
                    raise ValueError(f"Invalid joint metadata for {name}")
                types = types[:, native_order]
            xy = None
            sources = {"joint_metadata": digest(metadata)}
        boxes = None
        if self.tracks is not None:
            boxes = np.empty((len(frames), len(persons), 4), dtype=np.float64)
            for row, frame in enumerate(frames):
                tracks = self.tracks[(video, anchor)][int(frame)]
                if tracks.shape != (len(persons), 4):
                    raise ValueError(f"Track rows unavailable in {name} at {frame}")
                boxes[row] = tracks[native_order]
        ball_source = np.loadtxt(ball_file, dtype=np.int64, ndmin=2)
        if ball_source.shape != (cfg["ball_frame_count"],2):
            raise ValueError("Ball annotation length or width differs")
        ball_ids = anchor + cfg["ball_first_offset"] + np.arange(len(ball_source))
        ball = ball_source[indices(ball_ids, frames)]
        if boxes is not None and not np.isfinite(boxes).all():
            raise ValueError("Nonfinite native Volleyball annotations")
        sources.update(ball=digest(ball_file), tracks=self.track_hash)
        return Clip(name,anchor,frames,persons,xy,types,ball,boxes,sources)


DATASETS = {"volleyball_hrnet": Volleyball}
