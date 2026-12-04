import numpy as np

from ..point_indices import idxs


def interpolate(source,t,p,j,left,right):
    candidate=np.full((len(t),2),np.nan)
    l=left>=0
    r=right>=0
    for take,side in ((l & ~r,left),(r & ~l,right)):
        candidate[take]=source[side[take],p[take],j[take]]
    both=l&r
    start=source[left[both],p[both],j[both]]
    end=source[right[both],p[both],j[both]]
    slope=(end-start)/(right[both]-left[both])[:,None]
    candidate[both]=start+slope*(t[both]-left[both])[:,None]
    return candidate


def missing_candidates(s,states,row):
    raw=s["raw"]
    t,p,j=np.nonzero(s["explicit_missing"])
    left=s["left_frame"][t,p,j]
    right=s["right_frame"][t,p,j]
    finite_track=np.isfinite(raw).all(axis=(0,3))[p,j]
    cand=interpolate(raw,t,p,j,left,right)
    reason=np.zeros(len(t),np.uint8)
    reason[(left<0)&(right<0)]=1
    reason[~finite_track]=3
    reason[(reason==0)&~np.isfinite(cand).all(axis=1)]=4
    ok=reason==0
    cand[~ok]=np.nan
    first=np.where(left>=0,left+1,0)
    last=np.where(right>=0,right-1,len(raw)-1)
    if not finite_track.all():
        # A nonfinite frame splits an explicit gap even when it cannot serve as an anchor.
        observed_or_nonfinite=~s["explicit_missing"]
        frame=np.arange(len(raw))[:,None,None]
        previous=np.maximum.accumulate(np.where(observed_or_nonfinite,frame,-1),axis=0)
        following=np.minimum.accumulate(np.where(observed_or_nonfinite,frame,len(raw))[::-1],axis=0)[::-1]
        first=previous[t,p,j]+1
        last=following[t,p,j]-1
    data=dict(idx=idxs(row,t,p,j), observed_xy=raw[t,p,j],candidate_xy=cand,available=ok,write=ok,reason=reason,
              changed=np.zeros(len(t),bool),recovered_missing=ok,L_obs=s["scale"][p],
              left=left,right=right,first=first.astype(np.int8),last=last.astype(np.int8),
              length=s["gap_length"][t,p,j],kind=s["gap_kind"][t,p,j],
              left_state=np.where(left>=0,states[np.maximum(left,0),p,j],-1).astype(np.int8),
              right_state=np.where(right>=0,states[np.maximum(right,0),p,j],-1).astype(np.int8))
    return data
