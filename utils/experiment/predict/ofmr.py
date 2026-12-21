"""实验 3.1 的单窗恢复与端点核验。仅消费可观测输入、PAD 轨迹和完整写回。"""

import numpy as np

from atsr.ofmr.boundary_aware_linear_interpolator import interpolate
from atsr.ofmr.post_offset_endpoint_sampler import restore_missing
from utils.io import need
from .sor import full_alarm


def endpoints(z):
    """从原观测独立复核 PAD。缺口边界与最近观测分别求取，非有限点可截断缺口。"""
    x, obs, slots = z["raw"], z["observed"], z["occupied"]
    need(
        x.shape == (*obs.shape, 2)
        and x.dtype == np.float64
        and obs.dtype == slots.dtype == bool
        and slots.shape == (x.shape[1],),
        "Invalid OFMR layout",
    )
    finite = np.isfinite(x).all(-1)
    need(
        not (obs & (~finite | (x == 0).all(-1) | ~slots[None, :, None])).any(),
        "Invalid OFMR observation",
    )
    missing = finite & ~obs & slots[None, :, None]
    need(np.array_equal(missing, z["explicit_missing"]), "Invalid explicit_missing")
    t, p, j = np.nonzero(missing)
    # 在同一条轨迹内分别查找上一个和下一个观测，不排除已报警端点。
    frames = np.arange(len(x))[:, None]
    seen = obs[:, p, j]
    left = np.where(seen & (frames < t), frames, -1).max(0)
    right = np.where(seen & (frames > t), frames, len(x)).min(0)
    right[right == len(x)] = -1
    boundary = ~missing[:, p, j]
    start = np.where(boundary & (frames < t), frames + 1, 0).max(0)
    end = np.where(boundary & (frames > t), frames - 1, len(x) - 1).min(0)
    side = np.column_stack((left, right))
    present = side >= 0
    code = present[:, 0].astype(int) + 2 * present[:, 1]
    expected = dict(
        left_frame=left,
        right_frame=right,
        gap_length=end - start + 1,
        gap_kind=np.where(code, code, 4),
        filled=code > 0,
    )
    for name, v in expected.items():
        data = z[name]
        need(
            data.shape == obs.shape and np.array_equal(data[missing], v),
            f"Invalid PAD {name}",
        )
    # 临时骨架使用原始观测，不能用 Xoff。无端、空槽、非有限输入位置维持零。
    tmp = np.where(obs[..., None], x, 0.0)
    have = code > 0
    with np.errstate(over="ignore", invalid="ignore"):
        tmp[t[have], p[have], j[have]] = interpolate(
            x, t[have], p[have], j[have], left[have], right[have]
        )
    need(np.array_equal(tmp, z["temporary"], equal_nan=True), "Invalid PAD temporary")
    weights = present.astype(float)
    both = present.all(axis=1)
    weights[both, 1] = (t[both] - left[both]) / (right[both] - left[both])
    weights[both, 0] = 1.0 - weights[both, 1]
    return (t, p, j), side, weights, np.column_stack((start, end))


def recover(z, xoff, accepted, method):
    """两方案保留相同 Xoff，只更换读取缺口端点坐标的来源。"""
    need(method in ("M-A", "M-B"), "Unknown OFMR scheme")
    alarm = full_alarm(z)
    need(
        accepted.dtype == bool
        and accepted.shape == alarm.shape
        and xoff.dtype == np.float64
        and not (accepted & ~alarm).any(),
        "Invalid SOR acceptance",
    )
    (t, p, j), side, weights, gaps = endpoints(z)
    x = z["raw"]
    state = dict(z, alarm=alarm)
    with np.errstate(over="ignore", invalid="ignore"):
        result = restore_missing(state, xoff.copy(), accepted, method)
    need(
        np.array_equal(result["idx"][:, 1:], np.column_stack((t, p, j))),
        "OFMR index mismatch",
    )
    # 缺侧不进行索引。坐标用 NaN 表示无定义，权重为零。
    row, col = np.nonzero(side >= 0)
    loc = side[row, col], p[row], j[row]
    src = x if method == "M-A" else xoff
    values = np.full((*side.shape, 2), np.nan)
    values[row, col] = src[loc]
    flags = {}
    for name, mask in [("endpoint_alarm", alarm), ("endpoint_accepted", accepted)]:
        flags[name] = np.zeros_like(side, dtype=bool)
        flags[name][row, col] = mask[loc]
    valid = z["observed"]
    missing = z["explicit_missing"]
    write = np.zeros_like(missing)
    write[t, p, j] = result["written"]
    need(
        np.array_equal(result["coordinates"][~write], xoff[~write], equal_nan=True)
        and np.isfinite(result["coordinates"][write]).all()
        and np.array_equal(result["post_valid"], valid | write)
        and np.array_equal(result["M_remain"], missing & ~write),
        "Invalid OFMR write",
    )
    return dict(
        result,
        scheme=np.asarray(method),
        endpoints=side,
        gap=gaps,
        weights=weights,
        endpoint_xy=values,
        filled=z["filled"][t, p, j],
        write=write,
        gap_kind=z["gap_kind"][t, p, j],
        temporary=z["temporary"][t, p, j],
        **flags,
    )


def compare_recovery(a, b):
    """共同填补点上验证坐标差和端点改变量的关系。缺侧不能贡献位移。"""
    need(a["scheme"].item() == "M-A" and b["scheme"].item() == "M-B", "Wrong OFMR pair")
    for k in (
        "idx",
        "gap",
        "left",
        "right",
        "original_left",
        "original_right",
        "gap_kind",
        "temporary",
        "reason",
        "endpoints",
        "weights",
        "endpoint_alarm",
        "endpoint_accepted",
        "filled",
        "written",
        "write",
        "post_valid",
        "M_remain",
    ):
        if not np.array_equal(a[k], b[k], equal_nan=True):
            different: np.ndarray | list = (
                np.argwhere(~((a[k] == b[k]) | (np.isnan(a[k]) & np.isnan(b[k]))))
                if a[k].shape == b[k].shape
                else []
            )
            raise ValueError(
                f"OFMR mismatch {k}: {len(different)} differences, indices {different}"
            )
    mask = a["write"]
    need(
        np.array_equal(
            a["coordinates"][~mask], b["coordinates"][~mask], equal_nan=True
        ),
        "Mismatch outside OFMR writes",
    )
    sides = a["endpoints"] >= 0
    movement = np.zeros_like(a["endpoint_xy"])
    movement[sides] = b["endpoint_xy"][sides] - a["endpoint_xy"][sides]
    modified = np.linalg.norm(movement, axis=2) > 1e-6
    take = a["written"]
    delta = b["coordinates"][mask] - a["coordinates"][mask]
    implied = (a["weights"][take, :, None] * movement[take]).sum(axis=1)
    need(
        np.allclose(delta, implied, atol=1e-10, rtol=1e-12), "OFMR endpoint difference"
    )
    return dict(
        idx=a["idx"][take],
        delta=delta,
        weighted_delta=implied,
        used_modified=modified[take].any(axis=1),
        changed=np.linalg.norm(delta, axis=1) > 1e-6,
    )
