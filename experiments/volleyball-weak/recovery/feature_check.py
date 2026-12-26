"""WS-41 实验 3.2。只读三态特征，独立按双通道 COCO 含球图复核 RMFM。"""

import numpy as np

from utils.io import need

GROUPS = ("J_absolute", "J_relative", "V_1", "V_2", "B_vector", "B_angle", "M_1", "M_2")
COLUMNS = ("defined", "dependent", "changed", "eligible", "sum_abs_pre", "sum_abs_post")
# 官方 coco_ball-12 图的单槽局部父节点，最后一个为球的右腕父节点。
_PARENT = (0, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 0, 0, 11, 12, 13, 14, 10)
_RESIDUAL, _ARTIFICIAL, _INVALID = 1, 2, 4
_TOL = 1e-6


def _features(x):
    need(
        isinstance(x, np.ndarray)
        and x.shape == (4, 4, 41, 216, 1)
        and x.dtype == np.float64,
        "Expected WS-41 double JVBM",
    )
    # 两种步长共用 t=0…38，均保留末两帧结构零。
    need(not x[1::2, :, 39:].any(), "Nonzero V/M padding")
    return x.reshape(8, 2, 41, 12, 18)


def _dependencies(remaining, artificial, native, ball):
    """按位并集保留同一个分量所需的全部来源，重复触及也只计一次。"""
    node = np.zeros((41, 12, 18), dtype=np.uint8)
    node[..., :17] = (
        remaining.astype("u1") * _RESIDUAL
        | (remaining & artificial).astype("u1") * _ARTIFICIAL
        | native.astype("u1") * _INVALID
    )
    # 双零球只排除需要该球帧的配对误差，不影响屏蔽和变化统计。
    node[..., 17] = (~np.any(ball != 0, axis=1))[:, None] * _INVALID
    bone = node | node[..., _PARENT]
    yield node
    yield node | node[..., :1]
    yield node[:39] | node[1:40]
    yield node[:39] | node[2:41]
    yield bone
    yield bone
    yield bone[:39] | bone[1:40]
    yield bone[:39] | bone[2:41]


def measure(before, after, baseline, remaining, artificial, native, *, ball=None):
    """返回八组可累加的逐标量统计，B_angle 用 rad，其余组用 px。

    baseline 从原生输入直接构建，不经过修复和屏蔽。defined 排除整窗空槽及
    时序填零。dependent 含原生和人工剩余缺失，changed 使用严格大于 1e-6。
    eligible 只计依赖剩余人工缺失且原始依赖均有效、三态均有限的标量，
    含未改变者。两项绝对误差和共用该分母。空分母须在汇总时保留未定义。
    """
    p, q, ref = map(_features, (before, after, baseline))
    for x in (remaining, artificial, native):
        need(
            isinstance(x, np.ndarray) and x.shape == (41, 12, 17) and x.dtype == bool,
            "Expected boolean WS-41 mask",
        )
    if ball is None:
        ball = ref[0, :, :, 0, 17].T
    ball = np.asarray(ball)
    need(
        ball.shape == (41, 2)
        and ball.dtype.kind in "fiu"
        and np.isfinite(ball).all()
        and all(np.all(x[0, :, :, :, 17] == ball.T[:, :, None]) for x in (p, q, ref)),
        "Ball mismatch",
    )
    xy = ref[0, :, :, :, :17]
    need(np.isfinite(xy).all(), "Invalid original XY")
    observed = (xy != 0).any(axis=0)
    occupied = observed.any(axis=(0, 2))
    active = occupied[None, :, None]
    need(
        np.array_equal(native & active, ~observed & active)
        and not (artificial & ~observed).any()
        and not (remaining & (~active | ~(native | artificial))).any(),
        "Inconsistent missing sources",
    )
    need(np.isfinite(p).all(), "Nonfinite unmasked feature")
    scalars_per_frame = int(occupied.sum()) * 18 * 2
    result = {
        name: dict(
            defined=scalars_per_frame * (39 if name[0] in "VM" else 41),
            dependent=0,
            changed=0,
            eligible=0,
            sum_abs_pre=0.0,
            sum_abs_post=0.0,
        )
        for name in GROUPS
    }
    if not remaining.any():
        need(np.array_equal(p, q), "Changed without residual missingness")
        return result

    for i, flags in enumerate(_dependencies(remaining, artificial, native, ball)):
        name = GROUPS[i]
        k = (i, slice(None), slice(len(flags)))
        a, b, c = p[k], q[k], ref[k]
        dep = (flags & _RESIDUAL) != 0
        neutral = np.pi / 2 if name == "B_angle" else 0.0
        need(
            np.array_equal(np.where(dep, neutral, a), b),
            f"Incorrect RMFM output in {name}",
        )
        # 已核验屏蔽前为有限值，屏蔽后逐值等于原值或有限中性值。
        valid = ((flags & (_ARTIFICIAL | _INVALID)) == _ARTIFICIAL) & np.isfinite(c)
        base = c[valid]
        result[name].update(
            dependent=2 * int(dep.sum()),
            changed=int((np.abs(a[:, dep] - neutral) > _TOL).sum()),
            eligible=base.size,
            sum_abs_pre=float(np.abs(a[valid] - base).sum()),
            sum_abs_post=float(np.abs(b[valid] - base).sum()),
        )
    return result
