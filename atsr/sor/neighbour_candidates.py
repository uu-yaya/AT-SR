"""Blind R1 coordinate candidates and writeback. No label or original-clean inputs."""
import numpy as np
from ..point_indices import idxs

from .reference_features import (NEIGHBOURS, bone_features, full_states, guarded_norm,
                             motion_features, normalize, trace_neighbors)

G_THRESHOLD=1.330834063894972
HIGH_THRESHOLD=0.9406527705749415


def offset_candidates(s,mask,states,row,threshold):
    raw=s["raw"]
    t,p,j=np.nonzero(mask)
    if not s["observed"][t,p,j].all() or not ((t>=2)&(t<=17)).all():
        raise ValueError("报警目标必须是可检测的原始有效观测")
    coords=s["temporary"]
    refs_ok=s["observed"]|s["filled"]
    take=refs_ok[t-1,p,j]&refs_ok[t+1,p,j]
    with np.errstate(over="ignore",invalid="ignore"):
        cand=(coords[t-1,p,j]+coords[t+1,p,j])/2
    available=take & np.isfinite(cand).all(axis=1)
    reason=np.where(~take,2,np.where(~available,4,0)).astype(np.uint8)
    cand[~available]=np.nan
    changed=available & np.any(cand!=raw[t,p,j],axis=1)
    scale=s["scale"][p]
    score=s["score"][t-2,p,j]
    d=guarded_norm(raw[t,p,j]-cand)
    data=dict(idx=idxs(row,t,p,j),observed_xy=raw[t,p,j],candidate_xy=cand,available=available,write=available,
              changed=changed,reason=reason,L_obs=scale,score=score,threshold=np.full(len(t),threshold),
              ratio=score/threshold,distance_px=d,distance_L=normalize(d,scale))
    data.update(trace_neighbors(s,t,p,j,states,available))
    data.update(motion_features(s,t,p,j,states,scale))
    data.update(bone_features(s,t,p,j,states,cand))
    return data
