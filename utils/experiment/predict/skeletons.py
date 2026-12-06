from utils.io import observed


def coordinate_stages(exp, clip):
    raw = clip.xy
    obs = observed(raw) if clip.observed is None else clip.observed
    occupied = obs.any(axis=(0, 2)) if clip.occupied is None else clip.occupied
    arrays = dict(input=raw, observed=obs, occupied=occupied, frames=clip.frames, persons=clip.persons)
    if not exp.uses_repair:
        arrays["remaining"] = occupied[None, :, None] & ~obs
        return arrays, {}
    result = exp.repair_window(raw, observed=obs, occupied=occupied)
    arrays.update(
        repaired=result.model_coordinates, remaining=result.M_remain, recovered=result.missing_recovered
    )
    return arrays, {"temporary": result.pad.temporary, "after_offsets": result.after_offsets}
