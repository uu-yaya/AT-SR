import numpy as np

from ..sor.reference_features import full_states
from .boundary_aware_linear_interpolator import interpolate, missing_candidates
from .residual_missing_tagger import residual_state


def restore_missing(state, after_offsets, accepted, method):
    raw = state["raw"]
    observed, missing, alarm_g = (state[k] for k in ("observed", "explicit_missing", "alarm"))
    accepted = np.asarray(accepted)
    if method not in ("M-A", "M-B", "M-C"):
        raise ValueError("Unknown missing-coordinate strategy")
    if accepted.dtype != bool or accepted.shape != observed.shape or after_offsets.shape != raw.shape:
        raise ValueError("Offset decisions do not match the read-only window")
    if (accepted & ~observed).any() or (missing & observed).any():
        raise ValueError("Offset and missing targets must be disjoint")
    if (not np.array_equal(after_offsets[~accepted], raw[~accepted], equal_nan=True)
            or not np.isfinite(after_offsets[accepted]).all()):
        raise ValueError("Only accepted offsets may have finite updates")
    m = missing_candidates(state, full_states(state, alarm_g), row=0)
    t, person, joint = m["idx"][:, 1:].T
    left, right = m["left"].copy(), m["right"].copy()
    reason = m["reason"].copy()
    if method == "M-C":
        frames = np.arange(len(raw), dtype=np.int16)[:, None, None]
        allowed = observed & np.isfinite(raw).all(axis=-1) & (~alarm_g | accepted)
        prev = np.maximum.accumulate(np.where(allowed, frames, -1), axis=0)
        following = np.minimum.accumulate(np.where(allowed, frames, len(raw))[::-1], axis=0)[::-1]
        left, right = prev[t, person, joint], following[t, person, joint]
        right = np.where(right == len(raw), -1, right)
        interior = (m["left"] >= 0) & (m["right"] >= 0)
        reason[(reason == 0) & interior & ((left < 0) | (right < 0))] = 5
        reason[(reason == 0) & (left < 0) & (right < 0)] = 1
    source = raw if method == "M-A" else after_offsets
    xy = interpolate(source, t, person, joint, left, right)
    reason[(reason == 0) & ~np.isfinite(xy).all(axis=-1)] = 4
    success = reason == 0
    result = after_offsets.copy()
    key = (t[success], person[success], joint[success])
    result[key] = xy[success]
    post_valid, remaining = residual_state(observed, missing, key)
    return {"coordinates": result, "post_valid": post_valid,
            "M_remain": remaining, "idx": m["idx"], "left": left, "right": right,
            "original_left": m["left"], "original_right": m["right"],
            "written": success, "reason": reason}
