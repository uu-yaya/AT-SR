"""Pose-only reader installed by the command integration test."""

import hashlib

import numpy as np

from utils.readers.clip import Clip


class Reader:
    def __init__(self, exp):
        self.dataset = exp.dataset

    def samples(self, split, selected):
        if split != "dev" or selected not in (None, ["clip_A"]):
            raise ValueError("Unknown fixture split or sample")
        return ["clip_A"]

    def read(self, sample):
        xy = np.arange(20 * 2 * 17 * 2, dtype=float).reshape(20, 2, 17, 2) + 1
        from utils.readers.anatomy import COCO

        order = [COCO.index(n) for n in self.dataset.get("joint_names", COCO)]
        valid = np.ones(xy.shape[:-1], dtype=bool)
        valid[0, 0, 0] = False
        source_hash = hashlib.sha256(xy.tobytes()).hexdigest()
        xy = xy[:, :, order]
        return Clip(
            sample,
            80,
            np.arange(70, 90),
            np.array([12, 5]),
            xy,
            None,
            None,
            None,
            {"fixture": source_hash},
            observed=valid[:, :, order],
        )

    def source_hashes(self, sample):
        return self.read(sample).sources
