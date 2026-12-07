"""在封存坐标上计算像素误差、原始观测修改率及逐球员归一化误差。"""
from dataclasses import dataclass

import numpy as np

from atsr.recognizers.profiles import verify
from utils.io import observed
from utils.readers.anatomy import TORSO, canonical_names, joint_names, torso_scales


@dataclass
class PointMetric:
    unit: str
    numerator: float | int = 0
    denominator: int = 0
    invalid_scale_points: int = 0
    nonfinite_error_points: int = 0

    def add_normalized(self, mask, distances, scales):
        _, slots, _ = np.nonzero(mask)
        scale = scales[slots]
        errors = distances[mask]
        finite = np.isfinite(errors)
        usable = scale > 0
        ok = finite & usable
        self.denominator += len(errors)
        self.invalid_scale_points += int((~usable).sum())
        self.nonfinite_error_points += int((~finite).sum())
        with np.errstate(over="ignore"):
            normalized = errors[ok] / scale[ok]
        finite_values = np.isfinite(normalized)
        self.nonfinite_error_points += int((~finite_values).sum())
        self.numerator += float(normalized[finite_values].sum(dtype=np.float64))

    def report(self):
        reasons = []
        if not self.denominator:
            reasons.append("empty_set")
        if self.invalid_scale_points:
            reasons.append("invalid_reference_scale")
        if self.nonfinite_error_points or not np.isfinite(self.numerator):
            reasons.append("nonfinite_error")
        numerator = None if self.denominator and reasons else self.numerator
        detail = dict(numerator=numerator, denominator=self.denominator, unit=self.unit, reasons=reasons,
                      invalid_scale_points=self.invalid_scale_points, nonfinite_error_points=self.nonfinite_error_points)
        return (None if reasons else self.numerator / self.denominator), detail


def reference_scales(ref, valid, names, frames, persons):
    if set(TORSO) <= set(names) and len(names) == ref.shape[2]:
        scales, used = torso_scales(ref, valid, names)
        unavailable = "no_finite_positive_torso"
    else:
        scales = np.zeros(ref.shape[1])
        used = np.zeros(ref.shape[:2], dtype=bool)
        unavailable = "missing_torso_mapping"
    records = [dict(person=p, scale_px=float(scales[i]) if scales[i] > 0 else None,
                    frame_ids=frames[used[:, i]].tolist(), reason=None if scales[i] > 0 else unavailable)
               for i, p in enumerate(persons.tolist())]
    return scales, records


def pixel_error_sum(values, reference, mask):
    selected = values[mask]
    if np.issubdtype(np.result_type(values.dtype, reference.dtype), np.integer):
        selected = selected.astype(np.float64)
    return float(np.linalg.norm(selected - reference[mask], axis=-1).sum())


def mean_px(total, count):
    return total / count if count and np.isfinite(total) else None


def coordinate_metrics(run, samples, version, folder, manifest, arm):
    n_offset = n_missing = n_recovered = n_background = n_modified = 0
    n_original_observed = n_nonfinite_recovered = 0
    before_error = after_error = recovered_error = 0.0
    umr = PointMetric("ratio")
    off = PointMetric("torso_lengths")
    miss = PointMetric("torso_lengths")
    provenance = {}
    dataset = manifest.get("request", {}).get("dataset", {})
    names = canonical_names(joint_names(dataset))
    for sample in samples:
        meta = manifest["files"][sample]
        truth = folder / "evaluation_only" / (sample + ".npz")
        verify(truth, meta["truth"])
        with (
            np.load(truth, allow_pickle=False) as labels,
            np.load(run / sample / version / "coordinates.npz", allow_pickle=False) as coord,
        ):
            ref, offset, missing = labels["reference"], labels["offset"], labels["missing"]
            raw, final = coord["input"], coord[arm]
            valid = labels["reference_observed"] if "reference_observed" in labels else observed(ref)
            if ref.shape != final.shape or any(
                mask.shape != ref.shape[:-1] or mask.dtype != bool for mask in (offset, missing, valid)
            ):
                raise ValueError(f"{sample}/{version}: incompatible reference coordinates or evaluation masks")
            if arm == "input":
                recovered = np.zeros_like(missing)
            elif "recovered" in coord:
                recovered = missing & coord["recovered"]
            else:
                # Earlier sealed bundles retained occupancy and remaining-missing masks.
                recovered = missing & coord["occupied"][None, :, None] & ~coord["remaining"]

            background = (coord["observed"] if "observed" in coord else observed(raw)) & ~offset
            n_offset += int(offset.sum())
            before_error += pixel_error_sum(raw, ref, offset)
            after_error += pixel_error_sum(final, ref, offset)
            n_missing += int(missing.sum())
            n_original_observed += int(valid.sum())
            n_recovered += int(recovered.sum())
            recovered_error += pixel_error_sum(final, ref, recovered)
            n_background += int(background.sum())
            n_modified += int((np.any(final != raw, axis=-1) & background).sum())

            frames = coord["frames"] if "frames" in coord else np.arange(len(ref))
            persons = coord["persons"] if "persons" in coord else np.arange(ref.shape[1])
            scales, provenance[sample] = reference_scales(ref, valid, names, frames, persons)
            delta = final.astype(np.float64) - ref.astype(np.float64)
            distances = np.hypot(delta[..., 0], delta[..., 1])
            untouched = distances[valid & ~offset & ~missing]
            finite = np.isfinite(untouched)
            umr.denominator += len(untouched)
            umr.numerator += int((untouched[finite] > 1e-6).sum())
            umr.nonfinite_error_points += int((~finite).sum())

            finite_recovered = recovered & np.isfinite(final).all(axis=-1)
            n_nonfinite_recovered += int((recovered & ~finite_recovered).sum())
            off.add_normalized(offset, distances, scales)
            miss.add_normalized(finite_recovered, distances, scales)

    result = dict(
        offset_positions=n_offset,
        offset_before_mean_px=mean_px(before_error, n_offset),
        offset_after_mean_px=mean_px(after_error, n_offset),
        missing_positions=n_missing,
        original_observed_positions=n_original_observed,
        actual_missing_pct=100 * n_missing / n_original_observed if n_original_observed else None,
        recovered=n_recovered,
        recovery_rate=n_recovered / n_missing if n_missing else None,
        recovered_mean_px=mean_px(recovered_error, n_recovered),
        background_observations=n_background,
        background_changed=n_modified,
        background_change_rate=n_modified / n_background if n_background else None,
        finite_recovered=n_recovered - n_nonfinite_recovered,
        nonfinite_recovered=n_nonfinite_recovered,
        finite_recovery_rate=miss.denominator / n_missing if n_missing else None,
        reference_scales=provenance,
    )
    details = {}
    for key, metric in (("umr", umr), ("nme_off", off), ("nme_miss", miss)):
        result[key], details[key] = metric.report()
    result["metric_details"] = details
    return result
