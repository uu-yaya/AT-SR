from dataclasses import fields
import warnings

import numpy as np

from .missing_state_parser import PADResult, PADState, get_parameters, parse_observations
from .gap_endpoint_indexer import _temporary


def _body_scale(xy):
    anchors = (5, 6, 11, 12)
    valid = np.isfinite(xy[:,:,anchors]).all(axis=(2,3)) & np.any(xy[:,:,anchors] != 0, axis=-1).all(axis=2)
    shoulders = (xy[:,:,5] + xy[:,:,6]) * .5
    hips = (xy[:,:,11] + xy[:,:,12]) * .5
    distance = np.linalg.norm(shoulders - hips, axis=-1)
    valid &= np.isfinite(distance) & (distance > 0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        scale = np.nanmedian(np.where(valid, distance, np.nan), axis=0)
    return scale, valid


def detect_window(coordinates, *, observed=None, occupied=None, profile="PAD-G"):
    """Detect on one (20, players, 17, 2) 2-D coordinate window, without modifying the input.

    Optional boolean masks have shapes (20, players, 17) and (players,). A supplied observation
    mask can exclude an existing numeric coordinate. A declared occupied slot with no usable
    track remains distinguishable from an empty slot. Any nonfinite input rejects the window.
    """
    pars = get_parameters(profile)
    raw, xy, finite, valid, present, missing = parse_observations(coordinates, observed, occupied, pars)
    tmp = _temporary(xy, valid, missing)
    temp = tmp["temporary"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale, scale_frames = _body_scale(temp)
    first, last = pars.centres
    frames = np.arange(first, last+1)
    in_scope = (np.arange(len(xy)) >= first) & (np.arange(len(xy)) <= last)
    domain = in_scope[:,None,None] & valid
    centre_domain = valid[first:last+1]
    reason = np.zeros(centre_domain.shape, np.uint8)
    primary_reason = np.zeros_like(reason)
    reject = 0
    if not finite.all():
        reject = 3
    elif (not np.isfinite(temp[:,present]).all()
          or not np.any(temp[:,present] != 0, axis=-1).all()):
        reject = 1
    diff = centre_domain.copy()
    can = np.zeros_like(diff)
    peak = np.zeros_like(diff)
    score = np.full(diff.shape, np.nan, dtype=np.float64)
    if reject:
        diff[:] = False
    else:
        usable = np.isfinite(scale) & (scale > 0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            d = temp[first-2:last+1] - 2*temp[first-1:last+2] + temp[first:last+3]
            corrected = d - np.median(d,axis=2,keepdims=True)
            norms = np.linalg.norm(corrected,axis=-1)
            scores = norms / (2*np.where(usable,scale,1)[None,:,None])
        available = np.isfinite(scores)
        diff &= available[1:-1]
        reason |= (centre_domain & ~available[1:-1]).astype(np.uint8)
        reason |= (centre_domain & ~(available[:-2] & available[2:])).astype(np.uint8) << 1
        reason |= (centre_domain & ~usable[None,:,None]).astype(np.uint8) << 3
        for index in (3,1,0):
            primary_reason[(reason & (1 << index)) != 0] = index+1
        can = centre_domain & (reason == 0)
        score = np.where(centre_domain & usable[None,:,None] & available[1:-1], scores[1:-1], np.nan)
        peak = can & (scores[1:-1] > scores[:-2]) & (scores[1:-1] >= scores[2:])
    alarm = peak & (score > pars.threshold)
    state = np.full(valid.shape, PADState.EMPTY_SLOT, dtype=np.uint8)
    state[missing] = PADState.EXPLICIT_MISSING
    state[valid] = PADState.OBSERVED_OUTSIDE_SCOPE
    state[domain] = PADState.OBSERVED_UNDECIDABLE
    centre_state = state[first:last+1]
    centre_state[can] = PADState.OBSERVED_NO_ALARM
    centre_state[alarm] = PADState.OBSERVED_ALARM
    state[~finite] = PADState.NONFINITE
    five_obs = np.stack([valid[frames+d] for d in range(-2,3)],axis=-1)
    five_fill = np.stack([tmp["filled"][frames+d] for d in range(-2,3)],axis=-1)
    context_filled = five_fill.any(axis=-1)
    direct = can & context_filled
    motion = can & context_filled.any(axis=2, keepdims=True)
    anchors_filled = tmp["filled"][:,:,(5,6,11,12)].any(axis=2)
    scale_used = can & (anchors_filled & scale_frames).any(axis=0)[None,:,None]
    result = PADResult(parameters=pars,raw=raw,observed=valid,explicit_missing=missing,nonfinite=~finite,
                       occupied=present,frames=frames,frame_in_scope=in_scope,detection_domain=domain,state=state,
                       scale=scale,scale_valid_frames=scale_frames,diff=diff,can=can,peak=peak,alarm=alarm,
                       score=score,reason=reason,primary_reason=primary_reason,reject=reject,
                       five_frame_observed=five_obs,five_frame_filled=five_fill,direct_context_has_fill=direct,
                       motion_reference_has_fill=motion,scale_context_has_fill=scale_used,
                       any_context_has_fill=direct | motion | scale_used,**tmp)
    for field in fields(result):
        value = getattr(result, field.name)
        if isinstance(value,np.ndarray):
            value.setflags(write=False)
    return result
