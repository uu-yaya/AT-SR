"""对一个新窗口执行冻结的 PAD 检测、偏移修复和缺失恢复。"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files

import numpy as np
import yaml

from .terminal import current
from .observations import observed_coordinates
from .pad import PADResult, detect_window, get_parameters

from .sor.independent_temporal_reference_construction import apply_offsets, offset_candidates, prepare_offsets
from .ofmr.post_offset_endpoint_sampler import restore_missing
from .sor.bone_length_consistency_evaluation import candidate_evidence
from .sor.selective_candidate_gate import gate


CONFIG_SHA256 = "f3536b822c33622897761eaa4772edcc9e62862fb91a838b502f625e6b884a23"


@lru_cache(maxsize=1)
def _config():
    data = files("atsr.resources.volleyball").joinpath("atsr_1.0.0.yaml").read_bytes()
    if sha256(data).hexdigest() != CONFIG_SHA256:
        raise ValueError("The AT-SR 1.0.0 configuration does not match its freeze.")
    cfg = yaml.safe_load(data)
    expected = cfg["detector"]
    pad = get_parameters(expected["profile"])
    if (pad.version, pad.strategy, pad.threshold, pad.mode, pad.centres) != (
            expected["version"], expected["strategy"], expected["threshold"],
            expected["score_mode"], tuple(expected["centres_inclusive"])):
        raise ValueError("PAD configuration does not match AT-SR 1.0.0.")
    return cfg


@dataclass(frozen=True)
class RepairResult:
    coordinates: np.ndarray
    post_valid: np.ndarray
    M_remain: np.ndarray
    offset_accepted: np.ndarray
    offset_changed: np.ndarray
    missing_recovered: np.ndarray
    pad: PADResult
    candidates: dict
    evidence: dict
    evidence_source: np.ndarray
    missing_endpoints: dict
    after_offsets: np.ndarray

    @property
    def model_coordinates(self):
        """用修复后的有效状态准备人体坐标，保留合法的原点候选。"""
        return observed_coordinates(self.coordinates, self.post_valid & self.pad.occupied[None, :, None])


def repair_window(coordinates, *, observed=None, occupied=None):
    """修复形状为 (20, players, 17, 2) 的输入。可选掩码沿用 PAD 对原始观测状态的定义。

    稀疏索引从 0 开始，顺序为（窗口编号固定为 0、帧、球员、关节）。
    此调用只读取传入的观测，无需样本清单、训练数据、真值或识别模型。
    """
    cfg = _config()
    xy = np.asarray(coordinates)
    if (xy.ndim != 4 or xy.shape[0] != cfg["frames"] or xy.shape[2:] != (17, 2)
            or xy.dtype.kind not in "fiu" or not 1 <= xy.shape[1] <= 32768):
        raise ValueError("Expected real-valued (20, players, 17, 2) coordinates with indexable players.")
    pad = detect_window(xy.astype(np.float64, copy=False), observed=observed, occupied=occupied,
                        profile=cfg["detector"]["profile"])
    trace = current.get()
    if trace:
        trace.pad(pad)
    state = {k: getattr(pad, k) for k in (
        "raw", "temporary", "observed", "explicit_missing", "filled", "gap_kind", "gap_length",
        "left_frame", "right_frame", "score", "scale", "can", "reject")}
    alarm = np.zeros_like(pad.observed)
    alarm[pad.frames] = pad.alarm
    state["alarm"] = alarm
    spec = cfg["offset"]
    rows = offset_candidates(prepare_offsets(state), spec["method"],
                             max_span=spec["max_span"], base=spec["independent_reference"])
    evidence = candidate_evidence(state, rows)
    rule = cfg["gate"]
    selected, branch = gate(evidence, rule["method"], rule["threshold"], rule["fallback"], rule["no_virtual"])
    after_offsets = apply_offsets(pad.raw, rows, accepted=selected)
    accepted = np.zeros_like(alarm)
    accepted[tuple(rows["idx"][selected, 1:].T)] = True
    changed = np.zeros_like(alarm)
    changed[accepted] = np.any(after_offsets[accepted] != pad.raw[accepted], axis=-1)
    if trace:
        trace.offsets(rows, selected, after_offsets, changed)
    missing = restore_missing(state, after_offsets, accepted, cfg["missing"]["method"])
    if trace:
        trace.missing(missing)
    recovered = pad.explicit_missing & ~missing["M_remain"]
    endpoints = {k: missing[k] for k in ("idx", "left", "right", "written", "reason")}
    return RepairResult(coordinates=missing["coordinates"], post_valid=missing["post_valid"],
                        M_remain=missing["M_remain"], offset_accepted=accepted, offset_changed=changed,
                        missing_recovered=recovered, pad=pad, candidates=rows, evidence=evidence,
                        evidence_source=branch, missing_endpoints=endpoints, after_offsets=after_offsets)


def recognition_features(result, ball):
    from mpgcn.dataset.atsr_feeders.volleyball import build_features
    return build_features(result.model_coordinates, ball, result.M_remain)
