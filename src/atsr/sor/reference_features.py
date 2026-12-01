"""Observed evidence for an offset candidate; every reference refers to this input window."""
import warnings

import numpy as np


EDGES = np.array(((5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16)), dtype=np.int8)
EDGE_IDS = np.full((17,2), -1, np.int8)
NEIGHBOURS = EDGE_IDS.copy()
for j in range(17):
    ids = np.flatnonzero((EDGES == j).any(axis=1))
    EDGE_IDS[j,:len(ids)] = ids
    NEIGHBOURS[j,:len(ids)] = [next(int(k) for k in EDGES[e] if k != j) for e in ids]


def guarded_norm(x):
    with np.errstate(invalid="ignore", over="ignore"):
        return np.linalg.norm(x,axis=-1)


def normalize(distance, scale):
    result = np.full(distance.shape,np.nan)
    return np.divide(distance,scale,out=result,where=np.isfinite(distance)&np.isfinite(scale)&(scale>0))


def full_states(s, alarm):
    st = np.zeros(s["observed"].shape,np.int8)
    st[s["explicit_missing"]] = 1
    st[s["observed"]] = 2
    centre = st[2:18]
    centre[s["observed"][2:18]] = 3
    centre[s["can"]] = 4
    centre[alarm[2:18]] = 5
    st[~np.isfinite(s["raw"]).all(axis=-1)] = 6
    return st


def trace_neighbors(s, t, p, j, states, available):
    side = np.stack((t-1,t+1),axis=1)
    key = side,p[:,None],j[:,None]
    original=s["observed"][key]
    temporary=s["filled"][key] & np.isfinite(s["temporary"][key]).all(axis=-1)
    ref_kind=np.where(original,1,np.where(temporary,2,0)).astype(np.int8)
    underlying_left=s["left_frame"][key]
    underlying_right=s["right_frame"][key]
    self_ref = temporary & ((underlying_left==t[:,None]) | (underlying_right==t[:,None]))
    real_index=np.arange(len(s["raw"]))[None,:]
    track=p[:,None],j[:,None]
    timeline=(real_index,*track)
    endpoint=s["filled"][timeline] & ((s["left_frame"][timeline]==t[:,None]) | (s["right_frame"][timeline]==t[:,None]))
    obs=s["observed"][timeline]
    valid_non_alarm=obs & (states[timeline]!=5)
    nearest = {}
    for label,valid in (("ind",obs),("ind_noalarm",valid_non_alarm)):
        left=np.where(valid & (real_index<t[:,None]),real_index,-1).max(axis=1)
        right=np.where(valid & (real_index>t[:,None]),real_index,len(s["raw"])).min(axis=1)
        right=np.where(right<len(s["raw"]),right,-1)
        refs=np.stack((left,right),axis=1)
        nearest[label+"_left"]=left.astype(np.int8)
        nearest[label+"_right"]=right.astype(np.int8)
        nearest[label+"_states"]=np.where(refs>=0,states[np.maximum(refs,0),p[:,None],j[:,None]],-1).astype(np.int8)
        nearest[label+"_span"]=np.where((left>=0)&(right>=0),right-left,-1).astype(np.int8)
    return dict(ref_frames=side.astype(np.int8),ref_kind=ref_kind,ref_state=states[key],
                ref_left=underlying_left,ref_right=underlying_right,
                ref_xy=np.where((ref_kind!=0)[...,None],s["temporary"][key],np.nan),
                self_ref=self_ref & available[:,None],n_self=np.where(available,self_ref.sum(1),-1).astype(np.int8),
                endpoint_ever=endpoint.any(1),endpoint_near2=(endpoint & (np.abs(real_index-t[:,None])<=2)).any(1),
                n_original=(ref_kind==1).sum(1,dtype=np.int8),n_filled=(ref_kind==2).sum(1,dtype=np.int8),
                n_unavailable=(ref_kind==0).sum(1,dtype=np.int8),**nearest)


def motion_features(s,t,p,j,states,scale):
    frames = t[:,None]+np.array([-2,-1,1,2])[None,:]
    key = frames,p[:,None],j[:,None]
    observed = s["observed"][key]
    x = s["raw"][key]
    q_left = 2*x[:,1]-x[:,0]
    q_right = 2*x[:,2]-x[:,3]
    q_left[~observed[:,:2].all(1)] = np.nan
    q_right[~observed[:,2:].all(1)] = np.nan
    span=normalize(guarded_norm(x[:,2]-x[:,1]),scale)
    span[~observed[:,1:3].all(1)] = np.nan
    trend=normalize(guarded_norm(q_left-q_right),scale)
    temp=s["temporary"][key]
    temp_valid = observed | s["filled"][key]
    temp_span=normalize(guarded_norm(temp[:,2]-temp[:,1]),scale)
    temp_span[~temp_valid[:,1:3].all(1)] = np.nan
    def invalid_code(have,value):
        return np.select([~have,~np.isfinite(scale)|(scale<=0),~np.isfinite(value)],[1,2,3],default=0).astype(np.uint8)
    return dict(motion_span=span,motion_span_temp=temp_span,trend=trend,q_left=q_left,q_right=q_right,
                trend_states=states[key],motion_valid=np.isfinite(span),trend_valid=np.isfinite(trend),
                motion_temp_valid=np.isfinite(temp_span),
                motion_reason=invalid_code(observed[:,1:3].all(1),span),
                motion_temp_reason=invalid_code(temp_valid[:,1:3].all(1),temp_span),
                trend_reason=invalid_code(observed.all(1),trend))


def bone_features(s,t,p,j,states,candidate):
    raw=s["raw"]
    observed=s["observed"]
    edges=EDGE_IDS[j]
    neighbour=NEIGHBOURS[j]
    other=np.maximum(0,neighbour)
    kxy = raw[t[:,None],p[:,None],other]
    kstate = states[t[:,None],p[:,None],other]
    frame=np.arange(len(raw))[None,None,:]
    query=frame,p[:,None,None]
    u=raw[*query,j[:,None,None]]
    v=raw[*query,other[:,:,None]]
    history=guarded_norm(u-v)
    valid=(frame!=t[:,None,None]) & observed[*query,j[:,None,None]] & observed[*query,other[:,:,None]]
    valid &= np.isfinite(history) & (history>0) & (neighbour[:,:,None]>=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered",category=RuntimeWarning)
        baseline=np.nanmedian(np.where(valid,history,np.nan),axis=2)
    current=raw[t,p,j]
    before=guarded_norm(current[:,None,:]-kxy)
    after=guarded_norm(candidate[:,None,:]-kxy)
    use=(neighbour>=0) & observed[t[:,None],p[:,None],other] & np.isfinite(baseline)
    use &= np.isfinite(before) & np.isfinite(after)
    n=use.sum(axis=1,dtype=np.int8)
    edges_n=valid.sum(axis=2,dtype=np.int8)
    zb=np.divide(before-baseline,baseline,out=np.full_like(before,np.nan),where=use)
    za=np.divide(after-baseline,baseline,out=np.full_like(after,np.nan),where=use)
    have_neighbour=(neighbour>=0)&observed[t[:,None],p[:,None],other]
    bone_reason=np.select([~(neighbour>=0).any(1),~np.isfinite(candidate).all(1),~have_neighbour.any(1),
                           ~(have_neighbour&np.isfinite(baseline)).any(1), n==0],
                          [1,2,3,4,5],default=0).astype(np.uint8)
    out=dict(bone_edges=edges,bone_neighbor=neighbour,bone_ref=baseline,edge_ref_n=edges_n,
             neighbor_state=np.where(neighbour>=0,kstate,-1).astype(np.int8),bone_used=use,bone_n=n,
             bone_before_lengths=np.where(have_neighbour,before,np.nan),
             bone_after_lengths=np.where(have_neighbour,after,np.nan),bone_valid=n>0,bone_reason=bone_reason)
    for metric,op in (("ext",lambda a:np.maximum(a,0)),("abs",np.abs)):
        x,y=[np.divide(np.where(use,op(v),0).sum(axis=1),n,out=np.full(len(t),np.nan),where=n>0) for v in (zb,za)]
        out["bone_"+metric+"_before"]=x
        out["bone_"+metric+"_after"]=y
        out["bone_"+metric+"_gain"]=x-y
    return out
