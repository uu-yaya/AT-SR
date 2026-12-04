import warnings

import numpy as np
from .reference_features import bone_features, full_states


def candidate_evidence(state, rows):
    t, person, joint = rows["idx"][:, 1:].T
    xy = np.asarray(rows["candidate_xy"], dtype=np.float64)
    xy = np.where(rows["available"][:, None], xy, np.nan)
    g_alarm = state["alarm"]
    limb = bone_features(state, t, person, joint, full_states(state, g_alarm), xy)
    available = rows["available"] & np.isfinite(xy).all(axis=-1)
    result = {
        "available": available, "score": state["score"][t - 2, person, joint],
        "limb_ext": limb["bone_ext_gain"], "limb_abs": limb["bone_abs_gain"],
        "limb_n": limb["bone_n"], "limb_reason": limb["bone_reason"],
        "head_ext": np.full(len(t), np.nan), "head_abs": np.full(len(t), np.nan),
        "head_reference_n": np.zeros(len(t), dtype=np.int16),
        "head_reason": np.full(len(t), "outside_face", dtype="U24")
    }
    sel = np.flatnonzero(joint <= 4)
    if not len(sel):
        return result
    ft, fp, fj = t[sel], person[sel], joint[sel]
    raw, observed = state["raw"], state["observed"]
    frame = np.arange(len(raw))[None, :]
    track = (frame, fp[:, None])
    centre = (raw[*track, 5] + raw[*track, 6]) / 2
    distances = np.linalg.norm(raw[*track, fj[:, None]] - centre, axis=-1)
    valid = (observed[*track, 5] & observed[*track, 6] & observed[*track, fj[:, None]]
             & (frame != ft[:, None]) & np.isfinite(distances) & (distances > 0))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        reference = np.nanmedian(np.where(valid, distances, np.nan), axis=1)
    mid = (raw[ft, fp, 5] + raw[ft, fp, 6]) / 2
    shoulders = observed[ft, fp, 5] & observed[ft, fp, 6] & np.isfinite(mid).all(axis=-1)
    unflagged = ~(g_alarm[ft, fp, 5] | g_alarm[ft, fp, 6])
    usable = available[sel] & shoulders & unflagged & np.isfinite(reference) & (reference > 0)
    before = np.linalg.norm(raw[ft, fp, fj] - mid, axis=-1)
    after = np.linalg.norm(xy[sel] - mid, axis=-1)
    usable &= np.isfinite(before) & np.isfinite(after)
    b = np.divide(before - reference, reference, out=np.full(len(sel), np.nan), where=usable)
    a = np.divide(after - reference, reference, out=np.full(len(sel), np.nan), where=usable)
    result["head_ext"][sel] = np.maximum(b, 0) - np.maximum(a, 0)
    result["head_abs"][sel] = np.abs(b) - np.abs(a)
    result["head_reference_n"][sel] = valid.sum(axis=1)
    result["head_reason"][sel] = np.select(
        [~available[sel], ~shoulders, ~unflagged, ~np.isfinite(reference), ~usable],
        ["no_candidate", "invalid_shoulders", "G_flagged_shoulder", "no_positive_reference", "nonfinite_length"],
        default="ok")
    return result
