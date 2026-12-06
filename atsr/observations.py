"""为模型准备人体坐标，保留输入中的非有限值供下游校验。"""
import numpy as np


def observed_coordinates(raw, valid):
    # 按原生观测掩码屏蔽有限占位值，并保留 PAD 对非有限坐标的处理。
    reference = np.asarray(raw, dtype=np.float64)
    masked = ~valid & np.isfinite(reference).all(axis=-1) & np.any(reference != 0, axis=-1)
    if masked.any():
        reference = reference.copy()
        reference[masked] = 0
    return reference
