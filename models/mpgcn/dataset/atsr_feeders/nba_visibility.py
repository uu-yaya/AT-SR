"""NBA 方案 B。只在 OFMR 成功写回的位置用相同的端点及时间权重恢复可见度。"""
import numpy as np

from .nba_rmfm import HUMAN_SHAPE


def recover_visibility(visible, recovery):
    """从受扰输入的关节分数和单窗 OFMR 记录生成新的可见度数组。"""
    seen = np.asarray(recovery["observed"])
    valid = np.asarray(recovery["post_valid"])
    remain = np.asarray(recovery["M_remain"])
    for mask in (seen, valid, remain):
        if mask.shape != HUMAN_SHAPE or mask.dtype != np.bool_:
            raise ValueError("NBA 观测和恢复状态须为 (72,12,17) 布尔数组")
    v = np.asarray(visible, dtype=np.float64)
    if v.shape != HUMAN_SHAPE or not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
        raise ValueError("NBA 输入可见度须为 (72,12,17) 的 [0,1] 有限值")
    if np.any(valid & remain) or np.any(seen & ~valid):
        raise ValueError("NBA 观测与恢复状态冲突")
    out = np.where(seen, v, 0.)
    idx = np.asarray(recovery["idx"])
    written = np.asarray(recovery["written"])
    left, right = np.asarray(recovery["left"]), np.asarray(recovery["right"])
    if (idx.shape != (written.size, 4) or idx.dtype.kind not in "iu"
            or written.ndim != 1 or written.dtype != np.bool_
            or any(z.shape != written.shape or z.dtype.kind != "i" for z in (left, right))):
        raise ValueError("OFMR 端点与写回记录不匹配")
    key = idx[written, 1:].astype(np.intp)
    if not np.array_equal(key, np.argwhere(valid & ~seen)):
        raise ValueError("成功写回的位置或顺序与 OFMR 状态不匹配")
    t, p, j = key.T
    l, r = left[written].astype(np.intp), right[written].astype(np.intp)
    if (np.any((l < -1) | (l >= t) | (r < -1) | (r >= 72))
            or np.any((r >= 0) & (r <= t)) or np.any((l < 0) & (r < 0))):
        raise ValueError("OFMR 写回缺少合法端点")
    # 单侧时重复唯一端点，避免读取 -1 或此前填补过的值。
    a = np.where(l >= 0, l, r)
    b = np.where(r >= 0, r, l)
    if not (seen[a, p, j] & seen[b, p, j]).all():
        raise ValueError("可见度端点必须来自输入观测")
    start, end = out[a, p, j], out[b, p, j]
    out[t, p, j] = start + (end - start) / np.maximum(1, b - a) * (t - a)
    return out
