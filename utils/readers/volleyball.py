import re
import pickle

import numpy as np

from atsr.recognizers.profiles import artifact, digest, verify
from .clip import Clip, frame_offsets, indices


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


class Volleyball:
    def __init__(self, exp):
        self.cfg = exp.dataset
        self.root = artifact(exp.root, self.cfg, "raw_root")
        self.needs_ball = any("ball_xy" in m["requires"] for m in exp.models)
        self.tracks = None
        self.track_hash = None
        if "boxes" in self.cfg["fields"] and (
            (self.root / self.cfg["boxes_file"]).is_file()
            or any("boxes" in model["requires"] for model in exp.models)
        ):
            path = self.root / self.cfg["boxes_file"]
            self.track_hash = verify(path, self.cfg["boxes_sha256"])

    @staticmethod
    def validate_config(cfg):
        persons = cfg["person_ids"]
        if not persons or sorted(persons) != list(range(len(persons))):
            raise ValueError("Unsupported Volleyball person slots")
        if (cfg["observation_policy"], cfg["occupancy_policy"]) != (
            "finite_nonzero_xy",
            "any_observation_in_window",
        ):
            raise ValueError("Unknown Volleyball observation convention")
        if cfg.get("task") != "group_activity":
            raise ValueError("Unsupported Volleyball task")

    @staticmethod
    def validate_ids(cfg, split, selected):
        videos = cfg["splits"][split]
        for name in selected:
            if (
                not re.fullmatch(r"(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)", name)
                or int(name.split("-")[0]) not in videos
            ):
                raise ValueError(f"Expected canonical video-frame ID within {split}: {name}")

    @staticmethod
    def seed_words(sample):
        return list(map(int, sample.split("-")))

    def samples(self, split, selected):
        if selected is not None:
            self.validate_ids(self.cfg, split, selected)
        videos = (
            self.cfg["splits"][split]
            if selected is None
            else dict.fromkeys(int(name.split("-")[0]) for name in selected)
        )
        roster: list[str] = []
        for video in videos:
            file = self.root / "videos" / str(video) / "annotations.txt"
            with file.open() as stream:
                clips = [
                    int(line.split(maxsplit=1)[0].removesuffix(".jpg")) for line in stream if line.strip()
                ]
            if len(set(clips)) != len(clips):
                raise ValueError(f"Duplicate sample IDs in {file}")
            roster.extend(f"{video}-{clip}" for clip in sorted(clips))
        if selected is not None:
            absent = set(selected).difference(roster)
            if absent:
                raise ValueError(f"Samples outside the annotated {split} roster: {sorted(absent)}")
            roster = selected
        missing = [
            f"{sample}: {path}"
            for sample in roster
            for path in self.source_paths(sample).values()
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{split}: expected {len(roster)} samples; missing files: " + ", ".join(missing)
            )
        return roster

    def source_paths(self, name):
        video, anchor = map(int, name.split("-"))
        paths = {
            key: self.root / self.cfg[key + "_file"].format(video=video, clip=anchor)
            for key in (("pose", "ball") if "ball_xy" in self.cfg["fields"] else ("pose",))
        }

        if "ball" in paths and not self.needs_ball and not paths["ball"].exists():
            del paths["ball"]
        return paths

    def source_hashes(self, name):
        return {**{k: digest(p) for k, p in self.source_paths(name).items()}, "tracks": self.track_hash}

    def read(self, name):
        video, anchor = map(int, name.split("-"))
        cfg = self.cfg
        paths = self.source_paths(name)
        pose = paths["pose"]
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
        ball = None
        if "ball" in paths:
            ball_file = paths["ball"]
            ball_source = np.loadtxt(ball_file, dtype=np.int64, ndmin=2)
            if ball_source.shape != (cfg["ball_frame_count"], 2):
                raise ValueError("Ball annotation length or width differs")
            ball_ids = anchor + cfg["ball_first_offset"] + np.arange(len(ball_source))
            ball = ball_source[indices(ball_ids, frames)]
            sources["ball"] = digest(ball_file)
        if boxes is not None and not np.isfinite(boxes).all():
            raise ValueError("Nonfinite native Volleyball annotations")
        sources["tracks"] = self.track_hash
        return Clip(name, anchor, frames, persons, xy, types, ball, boxes, sources)
