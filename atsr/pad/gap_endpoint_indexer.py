"""为临时检测骨架插值，并记录缺口的原始端点。"""
import numpy as np


def _temporary(xy, observed, missing):
    """构建 R2 临时副本，记录每个显式缺口两侧的原始端点。"""
    n = len(xy)
    frame = np.arange(n)[:,None,None]
    left = np.maximum.accumulate(np.where(observed, frame, -1), axis=0)
    right = np.minimum.accumulate(np.where(observed, frame, n)[::-1], axis=0)[::-1]
    l_ok = missing & (left >= 0)
    r_ok = missing & (right < n)
    filled = l_ok | r_ok
    kind = l_ok.astype(np.uint8) + 2*r_ok.astype(np.uint8)
    kind[missing & ~filled] = 4
    result = xy.copy()
    # 临时骨架中，空人物槽位和被观测掩码排除的位置均置零。
    result[~observed] = 0
    for t,p,j in (np.nonzero(l_ok & ~r_ok), np.nonzero(r_ok & ~l_ok)):
        endpoint = np.where(l_ok[t,p,j], left[t,p,j], right[t,p,j])
        result[t,p,j] = xy[endpoint,p,j]
    t,p,j = np.nonzero(l_ok & r_ok)
    lo,hi = left[t,p,j], right[t,p,j]
    slope = (xy[hi,p,j] - xy[lo,p,j]) / (hi-lo)[:,None]
    result[t,p,j] = xy[lo,p,j] + slope * (t-lo)[:,None]
    # 缺口长度按连续显式缺失的帧数计算，窗口开头和结尾也按同一规则计数。
    prev_present = np.maximum.accumulate(np.where(~missing, frame, -1), axis=0)
    next_present = np.minimum.accumulate(np.where(~missing, frame, n)[::-1], axis=0)[::-1]
    gap_length = np.where(missing, next_present - prev_present - 1, 0).astype(np.int8)
    return dict(temporary=result, filled=filled, gap_kind=kind, gap_length=gap_length,
                left_frame=np.where(l_ok, left, -1).astype(np.int8),
                right_frame=np.where(r_ok, right, -1).astype(np.int8))
