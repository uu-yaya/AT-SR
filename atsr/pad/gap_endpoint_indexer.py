"""Temporary interpolation and original gap endpoints."""
import numpy as np


def _temporary(xy, observed, missing):
    """Build the R2 copy and both original endpoints for each explicit gap."""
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
    # Inactive/explicitly masked numeric values do not enter the temporary representation.
    result[~observed] = 0
    for t,p,j in (np.nonzero(l_ok & ~r_ok), np.nonzero(r_ok & ~l_ok)):
        endpoint = np.where(l_ok[t,p,j], left[t,p,j], right[t,p,j])
        result[t,p,j] = xy[endpoint,p,j]
    t,p,j = np.nonzero(l_ok & r_ok)
    lo,hi = left[t,p,j], right[t,p,j]
    slope = (xy[hi,p,j] - xy[lo,p,j]) / (hi-lo)[:,None]
    result[t,p,j] = xy[lo,p,j] + slope * (t-lo)[:,None]
    # Gap length is the length of the consecutive explicit-missing run, including at either boundary.
    prev_present = np.maximum.accumulate(np.where(~missing, frame, -1), axis=0)
    next_present = np.minimum.accumulate(np.where(~missing, frame, n)[::-1], axis=0)[::-1]
    gap_length = np.where(missing, next_present - prev_present - 1, 0).astype(np.int8)
    return dict(temporary=result, filled=filled, gap_kind=kind, gap_length=gap_length,
                left_frame=np.where(l_ok, left, -1).astype(np.int8),
                right_frame=np.where(r_ok, right, -1).astype(np.int8))
