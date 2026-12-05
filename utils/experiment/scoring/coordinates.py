import numpy as np

from atsr.recognizers.profiles import verify
from utils.io import observed


def coordinate_metrics(run, samples, version, folder, manifest, arm):
    n_offset = n_missing = n_recovered = n_background = n_modified = 0
    n_original_observed = 0
    before_error = after_error = recovered_error = 0.0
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
            if arm == "input":
                recovered = np.zeros_like(missing)
            elif "recovered" in coord:
                recovered = missing & coord["recovered"]
            else:
                # Earlier sealed bundles retained occupancy and remaining-missing masks.
                recovered = missing & coord["occupied"][None, :, None] & ~coord["remaining"]
            background = (coord['observed'] if 'observed' in coord else observed(raw)) & ~offset
            n_offset += int(offset.sum())
            before_error += float(np.linalg.norm(raw[offset] - ref[offset], axis=-1).sum())
            after_error += float(np.linalg.norm(final[offset] - ref[offset], axis=-1).sum())
            n_missing += int(missing.sum())
            n_original_observed += int((labels["reference_observed"] if "reference_observed" in labels else observed(ref)).sum())
            n_recovered += int(recovered.sum())
            recovered_error += float(np.linalg.norm(final[recovered] - ref[recovered], axis=-1).sum())
            n_background += int(background.sum())
            n_modified += int((np.any(final != raw, axis=-1) & background).sum())
    return dict(
        offset_positions=n_offset,
        offset_before_mean_px=before_error / n_offset if n_offset else None,
        offset_after_mean_px=after_error / n_offset if n_offset else None,
        missing_positions=n_missing,
        original_observed_positions=n_original_observed,
        actual_missing_pct=100 * n_missing / n_original_observed if n_original_observed else None,
        recovered=n_recovered,
        recovery_rate=n_recovered / n_missing if n_missing else None,
        recovered_mean_px=recovered_error / n_recovered if n_recovered else None,
        background_observations=n_background,
        background_changed=n_modified,
        background_change_rate=n_modified / n_background if n_background else None,
    )
