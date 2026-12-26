"""WS-2 的逐窗 PAD 和 NBA 的候选对照规则，限排球二维输入，阈值按窗口区分。"""

from types import SimpleNamespace

import numpy as np

from atsr.pipeline import _config
from atsr.pad.missing_state_parser import parse_observations
from atsr.pad.gap_endpoint_indexer import _temporary
from atsr.pad.temporal_offset_detector import _body_scale
from atsr.point_indices import idxs
from atsr.sor.reference_features import trace_neighbors
from atsr.sor.independent_temporal_reference_construction import (
    OffsetContext,
    offset_candidates,
)
from atsr.sor.selective_candidate_gate import gate
from atsr.ofmr.boundary_aware_linear_interpolator import interpolate, missing_candidates
from atsr.ofmr.residual_missing_tagger import residual_state
from mpgcn.dataset.atsr_feeders.volleyball_weak import build_features
from utils.experiment.predict import pad_components
from utils.experiment.sor_evidence import reductions, segments
from utils.io import need

# V 为全监督冻结值。R 与 W 分别为 WS-41 训练集的 0.5% 和 0.4% 标定值。
THRESHOLDS = {
    "V": _config()["detector"]["threshold"],
    "R": 0.766192800052835,
    "W": 0.8524561386391806,
}
ARMS = {f"AT-SR-{k}": k for k in THRESHOLDS} | {f"Naive-Rep-{k}": k for k in THRESHOLDS}
ABLATIONS = ("w/o ITRC", "w/o SCG", "w/o OFMR", "w/o RMFM")
RAW = ("Clean-Ref", "Unrepaired", "Mask-Only")


def trace(xy):
    xy = np.asarray(xy)
    n = len(xy)
    need(
        n in (41, 20)
        and xy.shape == (n, 12, 17, 2)
        and xy.dtype.kind in "fiu"
        and np.isfinite(xy).all(),
        "Expected finite 41- or 20-frame XY",
    )
    raw, values, _, obs, present, missing = parse_observations(
        xy, None, None, SimpleNamespace(n_frames=n, n_joints=17)
    )
    tmp = _temporary(values, obs, missing)
    temp = tmp["temporary"]
    scale, used = _body_scale(temp)
    reject = int(
        not (
            np.isfinite(temp[:, present]).all()
            and np.any(temp[:, present] != 0, axis=-1).all()
        )
    )
    pre = np.full((n - 2, 12, 17), np.nan)
    ref = np.full((n - 2, 12, 2), np.nan)
    if not reject:
        d = temp[:-2] - 2 * temp[1:-1] + temp[2:]
        ref[:, present] = np.median(d, axis=2)[:, present]
        usable = present & np.isfinite(scale) & (scale > 0)
        np.divide(
            np.linalg.norm(d - ref[:, :, None], axis=-1),
            2 * scale[None, :, None],
            out=pre,
            where=usable[None, :, None],
        )
    valid = np.isfinite(pre)
    domain = obs[2:-2]
    can = domain & valid[:-2] & valid[1:-1] & valid[2:]
    return dict(
        raw=raw,
        observed=obs,
        occupied=present,
        explicit_missing=missing,
        scale=scale,
        scale_valid_frames=used,
        reference_vector=ref,
        pre_score=pre,
        can=can,
        peak=pad_components.peak_mask(pre, can),
        score=np.where(domain, pre[1:-1], np.nan),
        reject=reject,
        **tmp,
    )


def _sor(z, states, alarm, cut, method):
    raw = z["raw"]
    t, p, j = np.nonzero(alarm)
    temp = z["temporary"]
    usable = z["observed"] | z["filled"]
    near = (temp[t - 1, p, j] + temp[t + 1, p, j]) * 0.5
    both = usable[t - 1, p, j] & usable[t + 1, p, j]
    av = both & np.isfinite(near).all(-1)
    near[~av] = np.nan
    old = trace_neighbors(z, t, p, j, states, av)
    score = z["score"][t - 2, p, j]
    thr = np.full(len(j), cut)
    old.update(
        idx=idxs(0, t, p, j),
        observed_xy=raw[t, p, j],
        candidate_xy=near,
        available=av,
        reason=np.where(~both, 2, np.where(av, 0, 4)),
        L_obs=z["scale"][p],
        score=score,
        ratio=score / thr,
        threshold=thr,
        selection_threshold=thr,
        is_g=np.ones(len(j), bool),
        is_high_only=np.zeros(len(j), bool),
    )
    rule = _config()["gate"]
    spec = _config()["offset"]
    naive = method.startswith("Naive-Rep")
    ctx = OffsetContext(raw, old)
    if naive or method == "w/o ITRC":
        rows = offset_candidates(ctx, "O0")
    else:
        rows = offset_candidates(
            ctx,
            spec["method"],
            max_span=spec["max_span"],
            base=spec["independent_reference"],
        )
    if naive:
        return rows, rows["available"]
    evidence = segments(z, alarm, rows)
    gain = reductions(evidence)["ext"]
    need(
        not (evidence["segment_reason"] == "nonfinite").any()
        and np.array_equal(evidence["used"].any(1), np.isfinite(gain)),
        "Invalid BLCE evidence",
    )
    data = dict(
        available=rows["available"],
        limb_ext=np.where(j > 4, gain, np.nan),
        head_ext=np.where(j <= 4, gain, np.nan),
    )
    selected, _ = gate(
        data,
        "G0" if method == "w/o SCG" else rule["method"],
        rule["threshold"],
        rule["fallback"],
        rule["no_virtual"],
    )
    return rows, selected


def repair(xy, method="AT-SR-W", *, cutoff=None):
    """先同步写回偏移候选，后按原端点恢复。6 帧限制只用于 ITRC。"""
    need(
        method in ARMS or method in ABLATIONS or method in ("Miss-Only", "Naive-Rep"),
        "Unknown repair",
    )
    z = trace(xy)
    if len(xy) == 20:
        need(
            method == "Miss-Only" or cutoff is not None or ARMS.get(method) == "V",
            "WS-20 requires its own calibration",
        )
    else:
        need(cutoff is None, "WS-41 threshold is fixed per method")
    cut = THRESHOLDS[ARMS.get(method, "W")] if cutoff is None else float(cutoff)
    need(np.isfinite(cut) and cut > 0, "Invalid PAD threshold")
    obs, miss = z["observed"], z["explicit_missing"]
    alarm = np.zeros_like(obs)
    if method != "Miss-Only":
        alarm[2:-2] = z["peak"] & (z["score"] > cut)
    states = np.zeros_like(obs, dtype=np.int8)
    states[miss], states[obs] = 1, 2
    center = states[2:-2]
    center[obs[2:-2]], center[z["can"]] = 3, 4
    states[alarm] = 5
    accepted = np.zeros_like(obs)
    xoff = z["raw"].copy()
    if alarm.any():
        rows, selected = _sor(z, states, alarm, cut, method)
        key = tuple(rows["idx"][selected, 1:].T)
        accepted[key] = True
        xoff[key] = rows["candidate_xy"][selected]
        need(
            not (accepted & ~alarm).any() and np.isfinite(xoff).all(),
            "Invalid SOR writes",
        )
    gaps = missing_candidates(z, states, row=0)
    t, p, j = gaps["idx"][:, 1:].T
    source = (
        z["raw"] if method.startswith("Naive-Rep") or method == "w/o OFMR" else xoff
    )
    fill = interpolate(source, t, p, j, gaps["left"], gaps["right"])
    written = gaps["available"] & np.isfinite(fill).all(-1)
    need(
        np.array_equal(written, (gaps["left"] >= 0) | (gaps["right"] >= 0)),
        "Unexpected nonfinite imputation",
    )
    key = t[written], p[written], j[written]
    out = xoff.copy()
    out[key] = fill[written]
    valid, remain = residual_state(obs, miss, key)
    return dict(
        observed=obs,
        occupied=z["occupied"],
        explicit_missing=miss,
        reject=z["reject"],
        alarm=alarm,
        accepted=accepted,
        after_offsets=xoff,
        coordinates=out,
        post_valid=valid,
        M_remain=remain,
        written=written,
        **{k: gaps[k] for k in ("idx", "left", "right")},
    )


def features(xy, ball, method):
    """固定人体原生分槽和球轨迹，仅返回四路二维坐标特征。"""
    if method in RAW:
        mask = None
        if method == "Mask-Only":
            obs = np.any(np.asarray(xy) != 0, axis=-1)
            mask = ~obs & obs.any(axis=(0, 2))[None, :, None]
        return build_features(xy, ball, mask)
    rec = repair(xy, method)
    mask = None if method == "w/o RMFM" else rec["M_remain"]
    return build_features(rec["coordinates"], ball, mask)


def detection_ablation(xy, detectors):
    """三种变体共享完整检测的可判定域，使用各自的训练集阈值。"""
    need(
        len(xy) == 41 and set(detectors) == {"PAD", *pad_components.ABLATIONS},
        "WS-41 component calibration required",
    )
    z = trace(xy)
    alarms = {"PAD": z["peak"] & (z["score"] > THRESHOLDS["W"])}
    for name in pad_components.ABLATIONS:
        item = detectors[name]
        need(
            item["alpha"] == 0.004
            and item["unit"] == ("pixel" if name == "ScaleNorm" else "torso_length")
            and np.isfinite(item["threshold"])
            and item["threshold"] > 0,
            "Invalid component calibration",
        )
        variant = pad_components.variant(z, name)
        alarms[name] = variant["selected"] & (
            variant["scores"][1:-1] > item["threshold"]
        )
    need(
        not any((a & ~z["can"]).any() for a in alarms.values()), "Outside common domain"
    )
    return z["can"], alarms
