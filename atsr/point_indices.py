import numpy as np


def idxs(row,t,p,j):
    return np.column_stack((np.full(t.shape,row),t,p,j)).astype(np.int16)
