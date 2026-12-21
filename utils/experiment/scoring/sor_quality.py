"""在预测全部验封后，按已登记成员取回同一片段的人工扰动与原始尺度。"""

from math import isfinite
from pathlib import Path

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from ..inputs.pad import token
from ..pad_contract import arrays, checked_json
from . import pad

EPS = 1e-6


def category(g):
    need(isfinite(g), "Nonfinite candidate gain")
    return "beneficial" if g > EPS else "harmful" if g < -EPS else "neutral"


def evaluation(base, prepared, members, rec):
    ref = prepared["source"]["batch"]
    path = Path(ref["path"])
    body = checked_json(path, ref["sha256"])
    roster = {token(row): row for row in body["inputs"]}
    for m in members:
        k = m["token"]
        rec["current"] = k
        row = roster[k]
        z = arrays(base / "public" / (k + ".npz"), m["sha256"])
        truth = pad.truth_arrays(path.parents[2], row)
        obs = truth["reference_observed"]
        off, miss = truth["offset"], truth["missing"]
        need(
            np.array_equal(z["observed"], obs & ~miss & ~z["nonfinite"])
            and not np.any(off & ~z["observed"])
            and not np.any(miss & ~obs),
            "Truth and observations disagree",
        )
        scales, _ = torso_scales(truth["reference"], obs, COCO)
        people = np.nonzero(off)[1]
        need(
            np.all(scales[people] > 0) and np.isfinite(scales[people]).all(),
            "Invalid reference scale",
        )
        info = {
            name: row[name]
            for name in (
                "condition",
                "video",
                "anchor",
                "input_id",
                "source_id",
                "truth_id",
                "seed",
                "draw",
            )
        }
        yield m, dict(info, token=k, group=m["group"]), z, truth, scales
    rec.pop("current")


def gains(z, truth, scales, d):
    loc = tuple(d["idx"][:, 1:].T)
    use = truth["offset"][loc] & d["available"]
    pos = tuple(a[use] for a in loc)
    ref = truth["reference"][pos]
    denom = scales[pos[1]]
    before = np.linalg.norm(z["raw"][pos] - ref, axis=-1) / denom
    after = np.linalg.norm(d["candidate_xy"][use] - ref, axis=-1) / denom
    need(
        np.isfinite(before).all() and np.isfinite(after).all(),
        "Nonfinite normalized error",
    )
    result = {}
    for i, b, a, s in zip(np.flatnonzero(use), before, after, denom, strict=True):
        g = float(b - a)
        result[int(i)] = dict(
            scale=float(s),
            input_error=float(b),
            candidate_error=float(a),
            gain=g,
            category=category(g),
        )
    return result
