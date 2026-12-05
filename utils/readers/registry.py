"""Dataset adapters are discovered by name, including installed atsr.readers entry points."""

import hashlib
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np

from .volleyball import Volleyball


def reader_type(name):
    if name == "volleyball_hrnet":
        return Volleyball
    matches = list(entry_points(group="atsr.readers", name=name))
    if len(matches) != 1:
        raise ValueError(f"Expected one registered dataset reader for {name!r}, found {len(matches)}")
    return matches[0].load()


def checked_samples(samples):
    if not isinstance(samples, list) or not samples or len(set(samples)) != len(samples):
        raise ValueError("Expected an ordered, nonempty list of unique sample IDs")
    for name in samples:
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name
            in {
                ".",
                "..",
                "scores",
                "evaluation_only",
                "manifest.json",
                "effective.yaml",
                "run.json",
                "predictions.json",
                "predictions_frozen.json",
                "run.log",
            }
            or "\\" in name
            or "\x00" in name
        ):
            raise ValueError(f"Invalid sample ID: {name!r}")
    return samples


def sample_seed(reader, sample, seed):
    if hasattr(reader, "seed_words"):
        return [seed, *reader.seed_words(sample)]
    key = hashlib.sha256(sample.encode("utf-8")).digest()
    return [seed, *np.frombuffer(key, dtype="<u4").tolist()]
