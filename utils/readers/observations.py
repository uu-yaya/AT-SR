"""按独立清单读取合成观测，核验文件及扰动前槽位。"""

from pathlib import Path

import numpy as np

from atsr.recognizers.profiles import verify
from utils.io import observed, read
from .clip import Clip, frame_offsets


class RegisteredObservations:
    synthetic = True

    def __init__(self, directory: Path, options: dict, cfg: dict):
        self.root = directory
        self.persons = np.asarray(cfg["person_ids"])
        self.offsets = np.asarray(frame_offsets(cfg))
        data = read(directory / options["observations"])
        self.version = data["version"]
        if not isinstance(self.version, str):
            raise ValueError("Invalid data version")
        self.records = []
        seen = set()
        assigned: dict[int, str] = {}
        splits = options["splits"]
        if not splits or len(set(splits)) != len(splits) or not set(splits) <= data["roster"].keys():
            raise ValueError("Expected unique registered splits")
        for split, rows in data["roster"].items():
            if not rows:
                raise ValueError(f"Empty split: {split}")
            for row in rows:
                key = (row["video"], row["anchor"])
                if any(type(i) is not int or i < 0 for i in key) or key in seen:
                    raise ValueError(f"Invalid or repeated registered clip {key}")
                if assigned.setdefault(key[0], split) != split:
                    raise ValueError(f"Source video {key[0]} shared by {assigned[key[0]]} and {split}")
                seen.add(key)
                if split in splits:
                    self.records.append((split, row))
        if not self.version or not self.records:
            raise ValueError("Empty synthetic registration")

    def clips(self):
        for split, row in self.records:
            path = self.root / row["file"]
            verify(path, row["sha256"])
            a, v = row["anchor"], row["video"]
            with np.load(path, allow_pickle=False) as f:
                xy, valid, slots = f["xy"], f["observed"], f["occupied"]
                if (
                    xy.ndim != 4
                    or xy.shape[-1] != 2
                    or xy.shape[:2] != (len(self.offsets), len(self.persons))
                    or xy.dtype.kind not in "iuf"
                    or not np.isfinite(xy).all()
                    or valid.shape != xy.shape[:-1]
                    or valid.dtype != bool
                    or np.any(valid & ~observed(xy))
                    or slots.dtype != bool
                    or not np.array_equal(slots, valid.any(axis=(0, 2)))
                    or f["persons"].dtype.kind not in "iu"
                    or f["frames"].dtype.kind not in "iu"
                    or not np.array_equal(f["persons"], self.persons)
                    or not np.array_equal(f["frames"], a + self.offsets)
                    or f["ball"].shape != (len(xy), 2)
                    or not np.isfinite(f["ball"]).all()
                ):
                    raise ValueError(f"Invalid registered observations for {v}-{a}")
                yield (
                    split,
                    v,
                    Clip(
                        f"{v}-{a}",
                        a,
                        f["frames"],
                        f["persons"],
                        xy,
                        None,
                        f["ball"],
                        None,
                        {"fixture": row["sha256"]},
                        valid,
                        slots,
                    ),
                )
