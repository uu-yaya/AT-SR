"""Prepare frame IDs and joint types separately for replay of frozen coordinates."""
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import numpy as np

from atsr.recognizers.profiles import artifact


def joint_metadata_root(project_root, dataset):
    return artifact(project_root, {
        "joint_metadata_root": dataset.get("joint_metadata_root", "data/volleyball/derived/joint_types"),
        "joint_metadata_root_env": "ATSR_VOLLEYBALL_JOINT_METADATA",
    }, "joint_metadata_root")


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
        joints[row, :len(values)] = values
    return frames, joints


def prepare_metadata(path, destination, frames, people):
    frame_ids, joints = native_pose(path, frames, people)
    types = joints[..., 2]
    if destination.exists():
        with np.load(destination, allow_pickle=False) as archive:
            if (set(archive.files) != {"frames", "joint_types"}
                    or not np.array_equal(archive["frames"], frame_ids)
                    or not np.array_equal(archive["joint_types"], types)):
                raise ValueError(f"Existing joint metadata differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
        stage = Path(staged.name)
    try:
        with stage.open("wb") as stream:
            np.savez_compressed(stream, frames=frame_ids, joint_types=types)
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
