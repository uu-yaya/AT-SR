"""从已封存的 PAD-G 观测核对参考帧身份，不构造候选或写回。"""

import numpy as np
from atsr.pipeline import _config
from atsr.sor.reference_features import full_states, trace_neighbors
from utils.io import need


def verify(z, alarm, d, method):
    def check(k, expected, dtype=None):
        v = np.asarray(expected, dtype=dtype)
        need(
            k in d
            and d[k].dtype == v.dtype
            and np.array_equal(d[k], v, equal_nan=v.dtype.kind == "f"),
            f"Wrong candidate evidence: {k}",
        )

    t, p, j = np.nonzero(alarm)
    n = len(t)
    check("idx", np.column_stack((np.zeros_like(t), t, p, j)), np.int16)
    check("observed_xy", z["raw"][alarm], float)
    check("L_obs", z["scale"][p])
    cfg = _config()
    threshold = cfg["detector"]["threshold"]
    for k in ("threshold", "selection_threshold"):
        check(k, np.full(n, threshold))
    score = z["score"][t - 2, p, j]
    check("score", score)
    check("ratio", score / threshold)
    check("is_g", np.ones(n, bool))
    check("is_high_only", np.zeros(n, bool))

    # O0 的相邻两帧与 O2 尝试的原始参考分列。只检查加法是否溢出。
    ok = z["observed"] | z["filled"]
    both = ok[t - 1, p, j] & ok[t + 1, p, j]
    xy = z["temporary"]
    with np.errstate(over="ignore", invalid="ignore"):
        adjacent = both & np.isfinite(xy[t - 1, p, j] + xy[t + 1, p, j]).all(1)
    refs = trace_neighbors(z, t, p, j, full_states(z, alarm), adjacent)
    check("o0_available", adjacent)
    for k in ("self_ref", "n_self"):
        check("o0_" + k, refs[k])
    independent = method != "O0"
    for k, at in (("left", t), ("right", t)):
        arr = refs["ind_noalarm_" + k] if independent else np.full(n, -1, np.int8)
        check(k, arr)
        check(k + "_distance", np.where(arr >= 0, np.abs(at - arr), -1), np.int8)
    sides = refs["ind_noalarm_states"] if independent else np.full((n, 2), -1, np.int8)
    check("reference_states", sides)
    span = refs["ind_noalarm_span"] if independent else np.full(n, -1, np.int8)
    check("span", span)
    check("bilateral", span >= 0)
    over = span > cfg["offset"]["max_span"]
    check("exceeded", over)
    attempt = over & (method == "O-FB")
    check("fallback_attempted", attempt)
    use_adj = adjacent & (attempt | (method == "O0"))
    check("fallback_used", attempt & adjacent)

    frames = np.stack([d["left"], d["right"]], axis=1)
    positions = z["raw"][frames, p[:, None], j[:, None]].astype(float)
    within = (span >= 0) & ~over
    # 仅当极值可能导致浮点溢出时才验证失败码 6 的数值前提。
    with np.errstate(over="ignore", invalid="ignore"):
        finite = np.isfinite(positions[:, 1] - positions[:, 0]).all(1)
    use_ind = within & finite
    valid = use_adj | use_ind
    check("available", valid)
    check(
        "source",
        np.where(use_adj, 1 if method == "O0" else 4, np.where(use_ind, 3, 0)),
        np.uint8,
    )
    fail = (
        np.where(both, 2, 1)
        if not independent
        else np.select([attempt, over, within], [5, 4, 6], default=3)
    )
    check("reason", np.where(valid, 0, fail), np.uint8)
    need(
        "candidate_xy" in d
        and d["candidate_xy"].shape == (n, 2)
        and d["candidate_xy"].dtype == np.float64
        and np.isfinite(d["candidate_xy"][valid]).all()
        and np.isnan(d["candidate_xy"][~valid]).all(),
        "Invalid candidate coordinates",
    )
    for k, v in (
        ("ref_frames", frames),
        ("ref_state", sides),
        ("ref_kind", 1),
        ("ref_left", -1),
        ("ref_right", -1),
        ("ref_xy", positions),
        ("self_ref", False),
    ):
        expected = np.full_like(
            refs[k], {"ref_kind": 0, "ref_xy": np.nan, "self_ref": False}.get(k, -1)
        )
        expected[use_adj] = refs[k][use_adj]
        expected[use_ind] = v[use_ind] if isinstance(v, np.ndarray) else v
        check(k, expected)
    check("n_self", np.where(valid, d["self_ref"].sum(1), -1), np.int8)

    # 参考和来源已从 PAD 逐列核实。仅对已存行核对冻结运算次序，
    # 不调用候选构造。候选和写回坐标同时错位时也必须拒绝。
    for source in (1, 3, 4):
        ids = np.flatnonzero(d["source"] == source)
        if not len(ids):
            continue
        left, right = d["ref_xy"][ids].transpose(1, 0, 2)
        if source == 3:
            a, b = d["ref_frames"][ids].T
            weight = (t[ids] - a) / (b - a)
            value = left + weight[:, None] * (right - left)
        else:
            value = (left + right) / 2
        bad = np.flatnonzero((d["candidate_xy"][ids] != value).any(1))
        if len(bad):
            i = ids[bad[0]]
            raise ValueError(
                f"candidate_xy {method} {d['idx'][i].tolist()} expected "
                f"{value[bad[0]].tolist()}, got {d['candidate_xy'][i].tolist()}"
            )
