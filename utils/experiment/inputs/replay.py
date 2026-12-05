"""Import a registered observation and its scoring masks during input preparation only."""

from pathlib import Path

import numpy as np

from atsr.recognizers.profiles import verify
from utils.io import bits


def replay_file(exp, condition, sample):
    entry = condition["replay"][sample]
    path = exp.directory / Path(entry["path"])
    verify(path, entry["sha256"])
    return path


def replay_clip(exp, condition, clip, valid):
    with np.load(replay_file(exp, condition, clip.name), allow_pickle=False) as saved:
        binding = {
            "sample": clip.name,
            "version": condition["id"],
            "split": exp.spec["split"],
            "adapter": exp.dataset["adapter"],
            "reference_sha256": bits(clip.xy),
        }
        if any(saved[key].item() != value for key, value in binding.items()):
            raise ValueError(f"Archived input identity differs: {clip.name}/{condition['id']}")
        if not np.array_equal(saved["frames"], clip.frames) or not np.array_equal(
            saved["persons"], clip.persons
        ):
            raise ValueError(f"Archived input frame or person order differs: {clip.name}")
        xy, missing, offset = saved["xy"], saved["missing"], saved["offset"]
    if (
        xy.shape != clip.xy.shape
        or xy.dtype.kind not in "fiu"
        or any(mask.dtype != bool or mask.shape != valid.shape for mask in (missing, offset))
        or np.any(missing & offset)
        or np.any((missing | offset) & ~valid)
    ):
        raise ValueError(f"Invalid archived coordinate or mask layout: {clip.name}")
    if not np.array_equal(
        xy[valid & ~(offset | missing)], clip.xy[valid & ~(offset | missing)], equal_nan=True
    ):
        raise ValueError(f"Archived background differs from the reference: {clip.name}")
    if (
        np.any(xy[missing] != 0)
        or not np.isfinite(xy[offset]).all()
        or np.any((xy[offset] == 0).all(axis=-1))
    ):
        raise ValueError(f"Archived injection contradicts its mask: {clip.name}")
    unchanged = offset & (xy == clip.xy).all(axis=-1)
    if unchanged.any():
        point = tuple(map(int, np.argwhere(unchanged)[0]))
        raise ValueError(f"{clip.name}/{condition['id']}: unchanged marked offset at {point}")
    return xy, missing, offset
