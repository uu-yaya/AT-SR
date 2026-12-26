"""WS-41. Keep the endpoints of the observed input, then sample the corrected XY."""

import numpy as np
from atsr.pad.gap_endpoint_indexer import _temporary
from atsr.ofmr.boundary_aware_linear_interpolator import interpolate
from atsr.ofmr.residual_missing_tagger import residual_state
from utils.io import need, observed

SHAPE = (41, 12, 17)


def restore_batch(raw, corrected, accepted):
    """Run independent B×41-frame inputs. No injected masks, original XY or IDs."""
    raw, corrected, accepted = map(np.asarray, (raw, corrected, accepted))
    need(
        raw.ndim == 5
        and raw.shape[1:] == (*SHAPE, 2)
        and 0 < len(raw) <= 128
        and raw.shape == corrected.shape
        and accepted.shape == raw.shape[:-1]
        and accepted.dtype == bool
        and raw.dtype == corrected.dtype == np.float64
        and np.isfinite(raw).all()
        and np.isfinite(corrected).all(),
        "WS-41 input",
    )
    obs = observed(raw)
    need(
        not (accepted & ~obs).any()
        and not (np.any(corrected != raw, axis=-1) & ~accepted).any(),
        "invalid offset write",
    )
    occupied = obs.any(axis=(1, 3))
    missing = ~obs & occupied[:, None, :, None]

    # Flatten only independent tracks. Interpolation never crosses a time boundary.
    def group(a):
        return a.swapaxes(0, 1).reshape(41, -1, *a.shape[3:])

    def separate(a):
        return a.reshape(41, len(raw), 12, *a.shape[2:]).swapaxes(0, 1)

    valid, miss = group(obs), group(missing)
    tmp = _temporary(group(raw), valid, miss)
    left, right = tmp["left_frame"], tmp["right_frame"]
    t, p, j = np.nonzero(miss)
    lo, hi = left[t, p, j], right[t, p, j]
    take = (lo >= 0) | (hi >= 0)
    restored = interpolate(group(corrected), t, p, j, lo, hi)
    need(np.array_equal(np.isfinite(restored).all(1), take), "nonfinite interpolation")
    key = t[take], p[take], j[take]
    final = group(corrected).copy()
    final[key] = restored[take]
    post, remain = residual_state(valid, miss, key)
    no_endpoint = ~obs.any(1) & occupied[:, :, None]
    need(
        np.array_equal(
            separate(remain), np.broadcast_to(no_endpoint[:, None], obs.shape)
        ),
        "no endpoint",
    )
    return dict(
        coordinates=separate(final),
        post_valid=separate(post),
        remaining=separate(remain),
        written=missing & ~separate(remain),
        left=separate(left),
        right=separate(right),
        input_fill=separate(tmp["temporary"]),
        explicit_missing=missing,
    )


def restore41(raw, corrected, accepted):
    """One native WS-41 input. input_fill values are for endpoint comparison only."""
    values = restore_batch(*(np.asarray(x)[None] for x in (raw, corrected, accepted)))
    return {k: v[0] for k, v in values.items()}
