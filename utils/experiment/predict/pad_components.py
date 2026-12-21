"""从完整 PAD 同版临时骨架派生实验 1.2 标定样本。"""

import numpy as np
from utils.io import need
from utils.readers.anatomy import torso_scales

ABLATIONS = ("MedSub", "ScaleNorm", "PeakFilter")
GROUPS = ("reference_norm", "reference_scale")
COMPONENTS = ABLATIONS + GROUPS


def peak_mask(score, can):
    left, centre, right = score[:-2], score[1:-1], score[2:]
    valid = np.isfinite(left) & np.isfinite(centre) & np.isfinite(right)
    need(not (can & ~valid).any(), "Nonfinite component score on common mask")
    return can & (centre > left) & (centre >= right)


def scale_peaks(norm, scale, can):
    valid = np.isfinite(scale) & (scale > 0)
    need(not can[:, ~valid].any(), "Invalid scale on common mask")
    full = norm / (2 * np.where(valid, scale, np.nan)[None, :, None])
    pixel = np.where(valid[None, :, None], norm / 2, np.nan)
    return (full, peak_mask(full, can)), (pixel, peak_mask(pixel, can))


def variant(z, component):
    need(component in ABLATIONS, "Unknown PAD component")
    can = z["can"]
    scale = z["scale"]
    temp = z["temporary"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        d = temp[:-2] - 2 * temp[1:-1] + temp[2:]
        ref = np.median(d, axis=2)
        if not z["reject"]:
            occupied = z["occupied"]
            need(
                np.array_equal(
                    ref[:, occupied], z["reference_vector"][:, occupied], equal_nan=True
                ),
                "Reference vector differs",
            )
        norm = np.linalg.norm(d - ref[:, :, None], axis=-1)
        if z["reject"]:
            norm[:] = np.nan
        norm[:, ~z["occupied"]] = np.nan
        (full, peaks), (pixel, local) = scale_peaks(norm, scale, can)
        full[~np.isfinite(full)] = np.nan
        need(np.array_equal(full, z["pre_score"], equal_nan=True), "Full score differs")
        need(np.array_equal(peaks, z["peak"]), "Full peak differs")
        if component == "MedSub":
            scores = np.linalg.norm(d, axis=-1) / (2 * scale[None, :, None])
            scores[~np.isfinite(full)] = np.nan
            selected = peak_mask(scores, can)
        elif component == "ScaleNorm":
            scores, selected = pixel, local
        else:
            scores, selected = full, can
    return dict(scores=scores, selected=selected, can=can)


def group_samples(z, component, names):
    occupied = z["occupied"]
    if component == "reference_norm":
        values = np.linalg.norm(z["reference_vector"][1:-1], axis=-1)
        active = np.broadcast_to(occupied, values.shape)
        rejected = active & bool(z["reject"])
    else:
        need(component == "reference_scale", "Unknown boundary")
        values, _ = torso_scales(z["raw"], z["observed"], names)
        active = occupied
        rejected = np.zeros_like(active)
    valid = active & ~rejected
    invalid = ~np.isfinite(values) | (
        (values <= 0) if component == "reference_scale" else (values < 0)
    )
    reasons = dict(
        unoccupied=int((~active).sum()),
        rejected=int(rejected.sum()),
        invalid=int((valid & invalid).sum()),
    )
    return np.where(valid & ~invalid, values, np.nan), reasons


def boundary(component, samples):
    good = np.isfinite(samples)
    if component == "reference_scale":
        good &= samples > 0
    values = samples[good]
    need(values.size, "Empty training group boundary")
    threshold = float(np.median(values))
    need(np.isfinite(threshold), "Invalid median")
    return dict(
        threshold=threshold,
        included=int(values.size),
        excluded=int(samples.size - values.size),
        below=int((values < threshold).sum()),
        at_or_above=int((values >= threshold).sum()),
        zeros=int((values == 0).sum()),
    )


def peak_differences(z, derived):
    """用独立的标量运算回查每个不同峰位，保留其前后比较值。"""
    records = []
    for i, p, j in np.argwhere(derived["selected"] ^ z["peak"]):
        t = z["temporary"][i : i + 5, p, j]
        scale = float(z["scale"][p])
        ref = z["reference_vector"][i : i + 3, p]
        lengths = np.linalg.norm(t[:-2] - 2 * t[1:-1] + t[2:] - ref, axis=-1).tolist()
        point = dict(
            frame=int(i + 2), slot=int(p), joint=int(j), scale=scale, norm=lengths
        )
        for key, divisor, pre, flag in (
            ("full", 2 * scale, z["pre_score"], z["peak"]),
            ("pixel", 2.0, derived["scores"], derived["selected"]),
        ):
            triple = [r / divisor for r in lengths]
            a, b, c = triple
            peak = b > a and b >= c
            need(
                triple == pre[i : i + 3, p, j].tolist() and peak == flag[i, p, j],
                f"Unexplained peak difference at {point}",
            )
            point[key] = dict(scores=triple, peak=peak, calibration=b if peak else 0.0)
        records.append(point)
    return records
