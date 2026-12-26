"""从验证集公开坐标和封存写回记录独立重建 WS-41 逐方案、逐版本结果。"""

import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np


_ARMS = ("G004", "J004", "G005", "J005")
_CLIPS = 773
_SHAPE = (19, 41, 12, 17)
_COUNTS = ("targets", "alarms", "tp", "accepted", "unperturbed", "modified")
_TOL = 1e-10


def _require(ok, message):
    if not ok:
        raise ValueError(f"WS-41 writeback audit: {message}")


def _reference(xy, truth, scale):
    """以原始输入的硬坐标差判定注入位置，逐一核对偏移掩码、尺度和幅度。"""
    _require(
        xy.shape == (*_SHAPE, 2) and xy.dtype.kind == "f" and np.isfinite(xy).all(),
        "invalid public coordinates",
    )
    _require(
        truth.shape == (19, 37, 12, 17)
        and truth.dtype == np.bool_
        and scale.shape == (12,)
        and np.isfinite(scale).all(),
        "invalid reference arrays",
    )
    clean = xy[0]
    observed = (clean[..., 0] != 0) | (clean[..., 1] != 0)
    targets = (xy[..., 0] != clean[..., 0]) | (xy[..., 1] != clean[..., 1])
    _require(
        not targets[:, :2].any()
        and not targets[:, -2:].any()
        and np.array_equal(targets[:, 2:-2], truth)
        and np.array_equal(targets[1::2], targets[2::2])
        and not (targets & ~observed).any(),
        "offset membership mismatch",
    )

    shoulder = (clean[:, :, 5] + clean[:, :, 6]) * 0.5
    hip = (clean[:, :, 11] + clean[:, :, 12]) * 0.5
    torso = shoulder - hip
    length = np.hypot(torso[..., 0], torso[..., 1])
    valid = observed[:, :, [5, 6, 11, 12]].all(axis=2) & (length > 0)
    reconstructed = np.array(
        [
            np.median(length[valid[:, p], p]) if valid[:, p].any() else 0.0
            for p in range(12)
        ]
    )
    _require(
        np.allclose(reconstructed, scale, rtol=0, atol=1e-9), "torso scale mismatch"
    )

    v, t, p, j = np.nonzero(targets)
    diff = xy[v, t, p, j] - clean[t, p, j]
    distance = np.hypot(diff[:, 0], diff[:, 1])
    _require(
        (scale[p] >= 5).all()
        and np.allclose(
            distance / scale[p], np.where(v % 2, 1.0, 2.0), rtol=0, atol=_TOL
        ),
        "offset magnitude mismatch",
    )
    return observed, targets


def _replay(
    xy, truth, scale, idx, accepted, candidate, available, counts, errors, distances
):
    observed, targets = _reference(xy, truth, scale)
    n = len(idx)
    _require(
        idx.shape == (n, 5)
        and idx.dtype.kind in "iu"
        and accepted.shape == available.shape == (n,)
        and accepted.dtype == available.dtype == np.bool_
        and candidate.shape == (n, 2)
        and candidate.dtype.kind == "f",
        "invalid sparse writeback arrays",
    )
    _require(
        not (accepted & ~available).any() and np.isfinite(candidate[available]).all(),
        "invalid candidate accepted or marked available",
    )
    arm, version, frame, slot, joint = idx.astype(np.intp, copy=False).T
    position = np.ravel_multi_index((arm, version, frame, slot, joint), (4, *_SHAPE))
    _require(
        len(np.unique(position)) == n
        and ((frame >= 2) & (frame < 39)).all()
        and observed[frame, slot, joint].all(),
        "duplicate or out-of-domain alarm",
    )

    background = observed & ~targets
    counts["targets"] += targets.sum(axis=(1, 2, 3))
    counts["unperturbed"] += background.sum(axis=(1, 2, 3))
    v, t, p, j = np.nonzero(targets)
    ref = xy[0, t, p, j]
    actual_hit = targets[version, frame, slot, joint]
    # 每次只展开一个方案的输出。未检出、不可用或未接受的偏移点保留输入。
    for a in range(len(_ARMS)):
        alarm = arm == a
        write = alarm & accepted
        counts["alarms"][a] += np.bincount(version[alarm], minlength=19)
        counts["accepted"][a] += np.bincount(version[write], minlength=19)
        hit = alarm & actual_hit
        counts["tp"][a] += np.bincount(version[hit], minlength=19)
        output = xy.copy()
        output[version[write], frame[write], slot[write], joint[write]] = candidate[
            write
        ]
        residual = output[v, t, p, j] - ref
        nme = np.hypot(residual[:, 0], residual[:, 1]) / scale[p]
        errors[a] += np.bincount(v, weights=nme, minlength=19)

        dx = output[..., 0] - xy[0, ..., 0]
        dy = output[..., 1] - xy[0, ..., 1]
        moved = np.hypot(dx, dy)
        changed = background & (moved > 1e-6)
        counts["modified"][a] += changed.sum(axis=(1, 2, 3))
        for k in np.flatnonzero(changed.any(axis=(1, 2, 3))):
            distances[a][k].append(moved[k][changed[k]])


def _compare(data, counts, errors, distances):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    fields = reader.fieldnames or []
    _require(len(fields) == len(set(fields)), "duplicate header")
    seen = set()
    max_error = dict.fromkeys(("nme_off", "umr", "mean_px", "median_px", "p95_px"), 0.0)
    for row in reader:
        _require(None not in row and None not in row.values(), "malformed row")
        a, v = _ARMS.index(row["arm"]), int(row["version"])
        _require(0 <= v < 19 and (a, v) not in seen, f"duplicate or invalid {(a, v)}")
        seen.add((a, v))
        c = {name: int(counts[name][a, v]) for name in _COUNTS}
        for name, value in c.items():
            _require(
                int(row[name]) == value,
                f"{_ARMS[a]} v{v} {name}: {row[name]} != {value}",
            )
        expected = dict(
            nme_off=errors[a, v] / c["targets"] if c["targets"] else None,
            umr=c["modified"] / c["unperturbed"] if c["unperturbed"] else None,
            mean_px=None,
            median_px=None,
            p95_px=None,
        )
        if c["modified"]:
            px = np.concatenate(distances[a][v])
            _require(len(px) == c["modified"], "modified distance population mismatch")
            median, p95 = np.quantile(px, [0.5, 0.95], method="linear")
            expected.update(mean_px=px.mean(), median_px=median, p95_px=p95)
        for name, value in expected.items():
            raw = row[name]
            if value is None:
                _require(raw == "", f"{_ARMS[a]} v{v} {name} should be blank")
            else:
                delta = abs(float(raw) - float(value))
                _require(
                    math.isfinite(delta) and delta <= _TOL,
                    f"{_ARMS[a]} v{v} {name}: {raw} != {value}",
                )
                max_error[name] = max(max_error[name], delta)
    _require(len(seen) == len(_ARMS) * 19, "incomplete rounds table")
    return max_error


def audit(work: Path, out: Path) -> dict:
    """只读复核 773 个验证片段、4 个方案和 19 个版本的 76 行评分。"""
    previous = work.parent / "ws-validation-20261226"
    paths = [f"{i:04d}" for i in range(_CLIPS)]
    for folder, ext in (
        (work / "sealed", ".npz"),
        (previous / "public", ".npy"),
        (previous / "truth", ".npz"),
    ):
        _require(
            sorted(p.stem for p in folder.glob("*" + ext)) == paths,
            f"missing or unexpected inputs in {folder}",
        )
    counts = {name: np.zeros((4, 19), dtype=np.int64) for name in _COUNTS}
    errors = np.zeros((4, 19), dtype=np.float64)
    distances = [[[] for _ in range(19)] for _ in _ARMS]
    for name in paths:
        xy = np.load(previous / "public" / f"{name}.npy", allow_pickle=False)
        with np.load(previous / "truth" / f"{name}.npz", allow_pickle=False) as z:
            scale, truth = z["scale"], z["truth"]
        with np.load(work / "sealed" / f"{name}.npz", allow_pickle=False) as z:
            try:
                _replay(
                    xy,
                    truth,
                    scale,
                    z["idx"],
                    z["accepted"],
                    z["candidate"],
                    z["available"],
                    counts,
                    errors,
                    distances,
                )
            except ValueError as exc:
                raise ValueError(f"clip {name}: {exc}") from exc
    data = (out / "rounds.csv").read_bytes()
    maximum = _compare(data, counts, errors, distances)
    return dict(
        verified=True,
        clips=len(paths),
        arms=list(_ARMS),
        versions=19,
        rows_checked=76,
        counts_checked=list(_COUNTS),
        maximum_absolute_error=maximum,
        abs_tol=_TOL,
        targets_by_version=counts["targets"][0].tolist(),
        alarms_by_arm=counts["alarms"].sum(axis=1).tolist(),
        modified_by_arm=counts["modified"].sum(axis=1).tolist(),
        rounds_sha256=hashlib.sha256(data).hexdigest(),
    )
