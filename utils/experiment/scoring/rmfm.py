"""表 57 的逐标量检查。仅由图、时间和掩码推导依赖，不调用屏蔽实现。"""

import numpy as np

from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph
from utils.io import need

TOL = 1e-6
SHAPE = (4, 4, 20, 216)


def _nodes(stream, channel):
    current = np.arange(216)
    g = volleyball_graph()
    if stream == "J" and channel >= 2:
        return current, np.asarray(g.center)
    if stream in ("B", "M"):
        return current, np.asarray(g.connect_joint)
    return (current,)


def trace(stream, channel, t, node):
    """标量由原槽位、关节、帧及坐标轴追溯。整窗空槽另由 occupied 排除。"""
    need(
        stream in tuple("JVBM")
        and channel in range(4)
        and t in range(20)
        and node in range(216),
        "Invalid feature index",
    )
    motion = stream in ("V", "M")
    frames: tuple[int, ...] = (t, t + 1 + channel // 2) if motion else (t,)
    if motion and t >= 18:
        frames = ()
    angle = stream == "B" and channel >= 2
    nodes = tuple(dict.fromkeys(int(x[node]) for x in _nodes(stream, channel)))
    return dict(
        defined=bool(frames),
        unit="rad" if angle else "px",
        axes=(0, 1) if angle else (channel % 2,),
        human=tuple((f, n // 18, n % 18) for f in frames for n in nodes if n % 18 < 17),
        ball=frames if node % 18 == 17 else (),
    )


def _touches(human, occupied, invalid_ball=None):
    need(occupied.shape == (12,) and occupied.dtype == bool, "Invalid slot mask")
    # 布尔并集使多个所需节点、两帧同时缺失仍只计一个标量。
    unavailable = np.zeros((20, 12, 18), bool)
    unavailable[:, :, :17] = human
    if invalid_ball is not None:
        unavailable[:, :, 17] = invalid_ball[:, None]
    unavailable = unavailable.reshape(20, 216)
    out = np.zeros(SHAPE, bool)
    for r, stream in enumerate("JVBM"):
        for c in range(4):
            values = np.logical_or.reduce(
                [unavailable[:, n] for n in _nodes(stream, c)]
            )
            if stream in ("M", "V"):
                step = 1 + c // 2
                out[r, c, :18] = values[:18] | values[step : 18 + step]
            else:
                out[r, c] = values
    return out & occupied.repeat(18)


def defined(occupied):
    need(occupied.shape == (12,) and occupied.dtype == bool, "Invalid slot mask")
    mask = np.broadcast_to(occupied.repeat(18), SHAPE).copy()
    mask[[1, 3], :, 18:] = False
    return mask


def dependencies(remaining, occupied):
    need(
        remaining.shape == (20, 12, 17) and remaining.dtype == bool,
        "Invalid remaining mask",
    )
    return _touches(remaining, occupied)


def available(observed, occupied, ball):
    """偏差评价的输入可比性。仅核所需的原观测和球帧，不改变屏蔽范围。"""
    need(
        observed.dtype == bool
        and observed.shape == (20, 12, 17)
        and ball.shape == (20, 2),
        "Invalid reference",
    )
    valid_ball = np.isfinite(ball).all(1) & (ball != 0).any(1)
    return defined(occupied) & ~_touches(~observed, occupied, ~valid_ball)


def audit(pre, post, remaining, occupied):
    need(
        pre.shape == post.shape == (*SHAPE, 1)
        and pre.dtype == post.dtype == np.float64,
        "Expected double JVBM",
    )
    p, q = pre[..., 0], post[..., 0]
    scope = defined(occupied)
    dep = dependencies(remaining, occupied)
    angle = np.zeros_like(scope)
    angle[2, 2:] = True
    both = np.isfinite(p) & np.isfinite(q)
    difference = np.zeros_like(p)
    with np.errstate(over="ignore"):
        np.subtract(p, q, out=difference, where=both)
    changed = np.abs(difference) > TOL
    checks = {}
    ok = True
    for name, group, finite, off in (
        ("independent", scope & ~dep, both, changed),
        ("angle", dep & angle, np.isfinite(q), np.abs(q - np.pi / 2) > TOL),
        ("pixel", dep & ~angle, np.isfinite(q), np.abs(q) > TOL),
    ):
        bad = np.argwhere(group & finite & off).tolist()
        missing = np.argwhere(group & ~finite).tolist()
        checks[name] = dict(
            total=int(group.sum()),
            violations=len(bad),
            unavailable=len(missing),
            bad=bad,
            unverifiable=missing,
        )
        ok = ok and not bad and not missing
    # 结构零单独留证，不并入表 57。
    tail = np.zeros_like(scope)
    tail[[1, 3], :, 18:] = True
    fixed = np.argwhere(tail & ((p != 0) | (q != 0))).tolist()

    def count(mask):
        return mask.reshape(4, 2, -1).sum(-1).tolist()

    return dict(
        ok=ok and not fixed,
        checks=checks,
        invalid_tail=fixed,
        invalid_pre=np.argwhere(scope & ~np.isfinite(p)).tolist(),
        defined=count(scope),
        dependent=count(dep),
        changed=count(dep & both & changed),
    )
