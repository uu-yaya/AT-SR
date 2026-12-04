"""Single-window R2-A1 candidates from the frozen PAD-G and R1 observation interface."""
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

import numpy as np

from .neighbour_candidates import G_THRESHOLD, HIGH_THRESHOLD, offset_candidates as r1_offsets
from .reference_features import full_states


class Source(IntEnum):
    NONE = 0
    O0 = 1
    O1 = 2
    O2 = 3
    O0_SPAN_FALLBACK = 4


class Reason(IntEnum):
    AVAILABLE = 0
    O0_NEIGHBOUR_UNAVAILABLE = 1
    O0_NONFINITE = 2
    NO_BILATERAL_ORIGINAL_REF = 3
    SPAN_EXCEEDED = 4
    SPAN_EXCEEDED_O0_UNAVAILABLE = 5
    NONFINITE_INDEPENDENT_CANDIDATE = 6


@dataclass(frozen=True)
class OffsetContext:
    raw: np.ndarray
    o0: object


_OBSERVATION_KEYS = ("raw", "temporary", "observed", "explicit_missing", "filled",
                     "left_frame", "right_frame", "scale", "can", "score", "alarm", "reject")
_R1_COLUMNS = ("idx", "observed_xy", "candidate_xy", "available", "reason", "L_obs", "score", "ratio",
               "threshold", "ref_frames", "ref_kind", "ref_left", "ref_right", "ref_xy",
               "ref_state", "self_ref", "n_self", "ind_left", "ind_right", "ind_states", "ind_span",
               "ind_noalarm_left", "ind_noalarm_right", "ind_noalarm_states", "ind_noalarm_span")


def _full_mask(mask, shape):
    values = np.asarray(mask)
    if values.dtype != np.bool_:
        raise ValueError("报警掩码必须为布尔值")
    if values.shape == shape:
        return values
    if values.shape != (16, *shape[1:]):
        raise ValueError("报警掩码须覆盖全窗20帧或16个中心帧")
    result = np.zeros(shape, dtype=bool)
    result[2:18] = values
    return result


def _prepare(pad_g, targets, row, pool):
    keys = _OBSERVATION_KEYS if pool=="G" else (*_OBSERVATION_KEYS,"peak")
    if isinstance(pad_g, dict):
        state = {name: pad_g[name] for name in keys}
    else:
        if pad_g.parameters.profile != "PAD-G" or pad_g.parameters.threshold != G_THRESHOLD:
            raise ValueError("A1 只接收冻结主档 PAD-G 的检测结果")
        state = {name: getattr(pad_g, name) for name in keys}
    raw = np.array(state["raw"], dtype=np.float64, copy=True)
    shape = raw.shape[:-1]
    if raw.ndim != 4 or raw.shape[0] != 20 or raw.shape[2:] != (17, 2):
        raise ValueError("需要单个20帧、COCO17二维坐标窗口")
    observed = np.asarray(state["observed"])
    if (observed.dtype != np.bool_ or observed.shape != shape or
            np.any(observed & ~np.isfinite(raw).all(axis=-1))):
        raise ValueError("原始有效掩码须含且仅声明有限观测")
    if not isinstance(row, (int, np.integer)) or not 0 <= row <= np.iinfo(np.int16).max:
        raise ValueError("样本行超出冻结R1行索引可表达范围")
    state["raw"] = raw
    g = _full_mask(state["alarm"], shape)
    centres = _full_mask(state["can"], shape)
    if (g[:2].any() or g[18:].any() or np.any(g & (~observed | ~centres)) or
            (state["reject"] != 0 and g.any())):
        raise ValueError("冻结报警与该样本的观测、判定域或拒绝状态不符")
    if pool=="G":
        selected = g if targets is None else _full_mask(targets, shape)
        if np.any(selected & ~g):
            raise ValueError("A1 的目标只能来自冻结 PAD-G 报警")
    else:
        peaks = _full_mask(state["peak"],shape)[2:18] & centres[2:18]
        score = np.asarray(state["score"])
        if score.shape!=peaks.shape:
            raise ValueError("冻结分数形状与中心帧不符")
        eligible=peaks & np.isfinite(score) & observed[2:18]
        expected_g=eligible & (score>G_THRESHOLD)
        if not np.array_equal(expected_g,g[2:18]):
            raise ValueError("G报警与同一分数、峰值、判定域不符")
        high = _full_mask(eligible & (score>HIGH_THRESHOLD),shape)
        selected = high & ~g if pool=="high_only" else high
        if state["reject"]!=0 and selected.any():
            raise ValueError("被拒绝窗口不能形成High报警")
    states = full_states(state, g)
    old = r1_offsets(state, selected, states, int(row), G_THRESHOLD)
    keep = {key: old[key] for key in _R1_COLUMNS}
    is_g=g[tuple(old["idx"][:,1:].T)]
    keep.update(is_g=is_g,is_high_only=~is_g,selection_threshold=np.where(is_g,G_THRESHOLD,HIGH_THRESHOLD))
    for array in keep.values():
        array.setflags(write=False)
    raw.setflags(write=False)
    return OffsetContext(raw=raw, o0=MappingProxyType(keep))


def prepare_offsets(pad_g, *, targets=None, row=0):
    """Freeze one observed window for A1. Optional targets select a subset of original G alarms."""
    return _prepare(pad_g,targets,row,"G")


def prepare_high_offsets(pad_g, *, pool="high_only", row=0):
    """B3-only: reuse an existing G calculation and process High−G, or compute the union once.

    Derive High from the same finite score/peak/can snapshot using the frozen High threshold.
    O2 keeps excluding original G alarms only. The gate score ratio always uses the G divisor.
    """
    if pool not in ("high_only","union"):
        raise ValueError("High候选池只允许high_only或union")
    return _prepare(pad_g,None,row,pool)


def _reference_diagnostics(o0, base, t):
    n = len(t)
    if base is None:
        return dict(left=np.full(n,-1,np.int8), right=np.full(n,-1,np.int8),
                    left_distance=np.full(n,-1,np.int8), right_distance=np.full(n,-1,np.int8),
                    span=np.full(n,-1,np.int8), bilateral=np.zeros(n,bool),
                    reference_states=np.full((n,2),-1,np.int8))
    key = "ind" if base == "O1" else "ind_noalarm"
    left, right = o0[key+"_left"], o0[key+"_right"]
    return dict(left=left, right=right, left_distance=np.where(left>=0,t-left,-1).astype(np.int8),
                right_distance=np.where(right>=0,right-t,-1).astype(np.int8),
                span=o0[key+"_span"], bilateral=(left>=0)&(right>=0), reference_states=o0[key+"_states"])


def offset_candidates(context, method, *, max_span=None, base=None):
    """Return one sparse attempt per target, including every failure, without writing coordinates.

    'left/right', their states, and 'span' describe the attempted independent pair. The 'ref_*'
    arrays describe the actually used pair, also on an O0 fallback. Frame indices are zero based.
    Unavailable candidates have NaN coordinates, no actual source, and n_self=-1.
    """
    if method not in ("O0","O1","O2","O-FB"):
        raise ValueError("未知A1候选方案")
    if method == "O0":
        if max_span is not None or base is not None:
            raise ValueError("基线O0没有跨度或独立参考参数")
    elif max_span not in (4, 6) or isinstance(max_span, bool):
        raise ValueError("预注册跨度只允许4或6帧")
    if (method == "O-FB" and base not in ("O1","O2")) or (method != "O-FB" and base is not None):
        raise ValueError("仅O-FB需要指定已选的O1或O2基准")
    independent = base if method == "O-FB" else (None if method == "O0" else method)
    old = context.o0
    t,p,j = old["idx"][:,1:].T
    n = len(t)
    lookup = _reference_diagnostics(old, independent, t)
    bilateral = lookup["bilateral"]
    within = np.zeros(n,bool) if independent is None else bilateral & (lookup["span"]<=max_span)
    exceeded = bilateral & ~within
    fallback_attempted = exceeded if method == "O-FB" else np.zeros(n,bool)
    fallback_used = fallback_attempted & old["available"]
    use_o0 = old["available"] if method == "O0" else fallback_used
    source = np.full(n,Source.NONE,dtype=np.uint8)
    reason = np.full(n,Reason.NO_BILATERAL_ORIGINAL_REF,dtype=np.uint8)
    candidate = np.full((n,2),np.nan)
    ref_frames = np.full((n,2),-1,np.int8)
    ref_state = np.full_like(ref_frames,-1)
    ref_kind = np.zeros_like(ref_frames)
    ref_left = np.full_like(ref_frames,-1)
    ref_right = np.full_like(ref_frames,-1)
    ref_xy = np.full((n,2,2),np.nan)
    self_ref = np.zeros((n,2),bool)
    values = dict(ref_frames=ref_frames,ref_state=ref_state,ref_kind=ref_kind,
                  ref_left=ref_left,ref_right=ref_right,ref_xy=ref_xy,self_ref=self_ref)
    for key, array in values.items():
        array[use_o0]=old[key][use_o0]
    candidate[use_o0]=old["candidate_xy"][use_o0]
    source[use_o0]=Source.O0 if method=="O0" else Source.O0_SPAN_FALLBACK
    if method == "O0":
        reason[:] = np.where(old["reason"]==2,Reason.O0_NEIGHBOUR_UNAVAILABLE,Reason.O0_NONFINITE)
    else:
        reason[exceeded] = Reason.SPAN_EXCEEDED
        reason[fallback_attempted & ~fallback_used] = Reason.SPAN_EXCEEDED_O0_UNAVAILABLE
        reach = np.flatnonzero(within)
        a,b = lookup["left"][reach],lookup["right"][reach]
        left = context.raw[a,p[reach],j[reach]]
        right = context.raw[b,p[reach],j[reach]]
        weight = (t[reach]-a)/(b-a)
        with np.errstate(over="ignore",invalid="ignore"):
            inter = left + weight[:,None]*(right-left)
        finite = np.isfinite(inter).all(axis=1)
        reason[reach[~finite]] = Reason.NONFINITE_INDEPENDENT_CANDIDATE
        used = reach[finite]
        candidate[used]=inter[finite]
        source[used]=Source.O1 if independent=="O1" else Source.O2
        ref_frames[used]=np.column_stack((a[finite],b[finite]))
        ref_state[used]=lookup["reference_states"][used]
        ref_kind[used]=1
        ref_xy[used]=np.stack((left[finite],right[finite]),axis=1)
    available=source!=Source.NONE
    reason[available]=Reason.AVAILABLE
    result=dict(idx=old["idx"],observed_xy=old["observed_xy"],candidate_xy=candidate,
                available=available,write=available,changed=available & np.any(candidate!=old["observed_xy"],axis=1),
                source=source,reason=reason,L_obs=old["L_obs"],score=old["score"],threshold=old["threshold"],
                is_g=old["is_g"],is_high_only=old["is_high_only"],selection_threshold=old["selection_threshold"],
                ratio=old["ratio"],exceeded=exceeded,fallback_attempted=fallback_attempted,fallback_used=fallback_used,
                o0_available=old["available"],o0_self_ref=old["self_ref"],o0_n_self=old["n_self"],
                n_self=np.where(available,self_ref.sum(1),-1).astype(np.int8),**lookup,**values)
    for array in result.values():
        array.setflags(write=False)
    return result


def apply_offsets(raw, rows, accepted=None):
    """Apply available, accepted candidates in one batch to a separate float64 copy."""
    x=np.array(raw,dtype=np.float64,copy=True)
    idx=rows["idx"]
    available=rows["available"]
    allowed=available if accepted is None else np.asarray(accepted)
    if allowed.shape!=available.shape or allowed.dtype!=np.bool_:
        raise ValueError("候选接受掩码须为与目标行对应的布尔数组")
    if x.ndim!=4 or x.shape[0]!=20 or x.shape[2:]!=(17,2) or idx.ndim!=2 or idx.shape!=(len(available),4):
        raise ValueError("坐标形状或窗口索引不正确")
    if len(idx) and (len(np.unique(idx[:,0]))!=1 or np.any(idx[:,1:]<0) or
                     np.any(idx[:,1:]>=np.asarray(x.shape[:-1]))):
        raise ValueError("写回目标必须在同一个窗口内")
    if len(idx) != len(np.unique(np.ravel_multi_index(idx[:,1:].T,x.shape[:-1]))):
        raise ValueError("候选包含重复的关节和帧")
    chosen=available & allowed
    candidate=rows["candidate_xy"][chosen]
    if not np.isfinite(candidate).all():
        raise ValueError("有效候选含非有限坐标")
    x[tuple(idx[chosen,1:].T)]=candidate
    return x
