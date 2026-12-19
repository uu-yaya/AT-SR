"""Volleyball 官方 216 节点图的分量依赖与整窗缺失专项。"""

import numpy as np

from utils.io import bits, sha


def dependency_mask(nodes, graph):
    bone = nodes | nodes[:, graph["connect_joint"]]
    result = np.zeros((4, 4, 20, 216, 1), bool)
    joint, motion, bones, bone_motion = result[..., 0]
    joint[:2] = nodes
    joint[2:] = nodes | nodes[:, graph["center"]]
    bones[:] = bone
    for step, channels in ((1, slice(2)), (2, slice(2, 4))):
        motion[channels, :18] = nodes[:18] | nodes[step : 18 + step]
        bone_motion[channels, :18] = bone[:18] | bone[step : 18 + step]
    return result


def check_window(xy, observed, occupied, ball):
    """此边界只接收当前可观测量。两个方案共用修复和特征构建结果。"""
    from atsr.pipeline import repair_window
    from atsr.msfe.residual_missing_feature_masking import mask_residual_features
    from mpgcn.dataset.atsr_feeders.volleyball import build_features, volleyball_graph

    result = repair_window(xy, observed=observed, occupied=occupied)
    pad = result.pad
    explicit = occupied[None, :, None] & ~observed
    no_endpoints = np.broadcast_to(explicit.all(axis=0), explicit.shape)
    if not np.array_equal(explicit, pad.explicit_missing) or not np.array_equal(occupied, pad.occupied):
        raise ValueError("PAD explicit missing or occupancy differs")
    if no_endpoints.any() and (
        pad.reject_reason != "partial_observation" or pad.can.any() or pad.alarm.any()
    ):
        raise ValueError("Whole-window missing track did not suspend detection")
    ep = result.missing_endpoints
    loc = tuple(ep["idx"][:, 1:].T)
    written = np.zeros_like(explicit)
    written[loc] = ep["written"]
    if (
        not np.array_equal(ep["idx"][:, 1:], np.argwhere(explicit))
        or not np.array_equal(written, result.missing_recovered)
        or not np.array_equal(explicit & ~written, result.M_remain)
        or np.any(written[no_endpoints])
        or np.any(pad.filled[no_endpoints])
        or np.any(pad.gap_length[no_endpoints] != len(xy))
        or any(np.any(frame[no_endpoints] != -1) for frame in (pad.left_frame, pad.right_frame))
        or any(np.any(ep[key][no_endpoints[loc]] != -1) for key in ("left", "right"))
    ):
        raise ValueError("Gap endpoint or OFMR write flag mismatch")
    graph = volleyball_graph()
    before = build_features(result.model_coordinates, ball)
    after = mask_residual_features(before.copy(), result.M_remain, graph.center, graph.connect_joint)
    nodes = np.pad(result.M_remain, ((0, 0), (0, 0), (0, 1))).reshape(len(xy), -1)
    mask = dependency_mask(nodes, dict(center=graph.center, connect_joint=graph.connect_joint))
    expected = before.copy()
    expected[mask] = 0
    angles = mask[2, 2:]
    expected[2, 2:][angles] = np.arccos(0.0)
    if not np.isfinite(before).all() or not np.array_equal(expected, after):
        raise ValueError("RMFM channel mismatch")
    changed = mask & np.isfinite(before) & np.isfinite(after) & (np.abs(before - after) > 1e-6)
    info = dict(
        reject_reason=pad.reject_reason,
        pad_skipped=bool(pad.reject),
        explicit=int(explicit.sum()),
        no_endpoints=int(no_endpoints.sum()),
        written=int(written.sum()),
        remaining=int(result.M_remain.sum()),
        feature_shape=list(before.shape),
        feature_dtype=before.dtype.str,
        masked=mask.sum((1, 2, 3, 4)).tolist(),
        epsilon_f=1e-6,
        changed=changed.sum((1, 2, 3, 4)).tolist(),
        before=bits(before),
        after=bits(after),
    )
    arrays = dict(
        explicit=explicit,
        no_endpoints=no_endpoints,
        written=written,
        remaining=result.M_remain,
        left=pad.left_frame,
        right=pad.right_frame,
        rmfm=mask,
        ofmr=ep["idx"],
        reason=ep["reason"],
    )
    return info, arrays


def feature_versions():
    from pathlib import Path
    from atsr import pipeline
    from mpgcn.dataset.atsr_feeders import volleyball

    atsr = Path(pipeline.__file__).parent
    model = Path(volleyball.__file__).parents[1]
    return {
        "atsr": {
            str(path.relative_to(atsr)): sha(path)
            for pattern in (
                "pipeline.py",
                "observations.py",
                "pad/*.py",
                "sor/*.py",
                "ofmr/*.py",
                "msfe/*.py",
                "resources/volleyball/*.yaml",
                "resources/volleyball/*.json",
            )
            for path in atsr.glob(pattern)
        },
        "mpgcn": {f: sha(model / f) for f in ("atsr_feeders/volleyball.py", "utils.py", "graphs.py")},
        "validator": sha(Path(__file__)),
    }
