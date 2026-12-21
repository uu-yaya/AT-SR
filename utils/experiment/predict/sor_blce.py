"""V06 只评价完整 ITRC 候选。左右两列为四肢邻边，末列为头肩虚拟骨段。"""

import warnings

import numpy as np

from atsr.pipeline import _config
from atsr.sor.bone_length_consistency_evaluation import candidate_evidence
from atsr.sor.reference_features import NEIGHBOURS, EDGE_IDS
from utils.io import need, sha
from ..pad_contract import ROOT
from . import sor_stage, sor_candidates, sor_extra


def version():
    info = sor_stage.version("blce")
    info["threshold_diagnostic"] = _config()["gate"]["threshold"]
    for path in (
        "utils/experiment/predict/sor_extra.py",
        "utils/experiment/inputs/sor_joint.py",
        "utils/experiment/inputs/sor_extra.py",
        "atsr/sor/bone_length_consistency_evaluation.py",
        "utils/experiment/predict/sor_blce.py",
    ):
        info["implementation"][path] = sha(ROOT / path)
    return info


def segments(z, alarm, rows):
    t, p, j = rows["idx"][:, 1:].T
    n = len(t)
    raw, obs = z["raw"], z["observed"]
    f = np.arange(len(raw))[None, None, :]
    slot = p[:, None, None]
    face = j <= 4
    neighbours = NEIGHBOURS[j]
    present = np.column_stack((neighbours >= 0, face))
    other = np.maximum(0, neighbours)[:, :, None]
    anchors = raw[f, slot, other]
    visible = obs[f, slot, other]
    shoulders = (raw[f, slot, 5] + raw[f, slot, 6]) / 2
    anchors = np.concatenate((anchors, shoulders), axis=1)
    visible = np.concatenate((visible, obs[f, slot, 5] & obs[f, slot, 6]), axis=1)
    lengths = np.linalg.norm(raw[f, slot, j[:, None, None]] - anchors, axis=-1)
    usable = present[:, :, None] & visible & obs[f, slot, j[:, None, None]]
    history = usable & (f != t[:, None, None]) & np.isfinite(lengths) & (lengths > 0)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        ref = np.nanmedian(np.where(history, lengths, np.nan), axis=2)
    idx = np.arange(n)[:, None], np.arange(3), t[:, None]
    seen = usable[idx]
    before = np.where(seen, lengths[idx], np.nan)
    after = np.where(
        seen,
        np.linalg.norm(rows["candidate_xy"][:, None, :] - anchors[idx], axis=-1),
        np.nan,
    )
    flagged = np.zeros_like(seen)
    flagged[:, :2] = alarm[t[:, None], p[:, None], other[:, :, 0]] & present[:, :2]
    flagged[:, 2] = face & (alarm[t, p, 5] | alarm[t, p, 6])
    reject = flagged.copy()
    reject[:, :2] = False  # 四肢邻点允许已报警。参考帧同样不按报警排除。
    reasons = np.select(
        [
            ~present,
            ~rows["available"][:, None],
            ~seen,
            reject,
            ~history.any(2),
            ~np.isfinite(ref) | ~np.isfinite(before) | ~np.isfinite(after),
        ],
        [
            "outside",
            "no_candidate",
            "missing_neighbour",
            "shoulder_alarm",
            "no_positive_reference",
            "nonfinite",
        ],
        default="ok",
    )
    used = reasons == "ok"
    return dict(
        edge_id=EDGE_IDS[j],
        neighbour=neighbours,
        face=face,
        shoulder_observed=obs[t[:, None], p[:, None], [5, 6]],
        shoulder_alarm=alarm[t[:, None], p[:, None], [5, 6]],
        neighbour_alarm=flagged,
        segment_reason=reasons,
        used=used,
        history=history,
        reference_lengths=np.where(history, lengths, np.nan),
        reference=ref,
        before=before,
        after=after,
    )


def reductions(e):
    """同一有效骨段集。alt_* 只用于诊断浮点次序，不能送入门控。"""
    used = e["used"]
    n = used.sum(1)
    ref = e["reference"]
    result = {}
    for name, op in (("ext", lambda x: np.maximum(x, 0)), ("abs", np.abs)):

        def avg(values):
            return np.divide(values.sum(1), n, out=np.full(len(n), np.nan), where=n > 0)

        before, after = [
            op(np.divide(e[k] - ref, ref, out=np.zeros_like(ref), where=used))
            for k in ("before", "after")
        ]
        result[name] = avg(before) - avg(after)
        result["alt_" + name] = avg(before - after)
        need(
            np.isfinite(result[name][n > 0]).all()
            and np.isfinite(result["alt_" + name][n > 0]).all(),
            "Nonfinite BLCE reduction",
        )
    return result


def compute(z, alarm, method):
    need(method == "BLCE", "Unknown evidence method")
    rows = sor_candidates.candidate_rows(z)
    # 保留 16 个中心分数，只有报警映射到 20 帧。冻结函数不做门控或写回。
    with np.errstate(over="ignore", invalid="ignore"):
        frozen = candidate_evidence(dict(z, alarm=alarm), rows)
        e = segments(z, alarm, rows)
        scores = reductions(e)
    need(
        np.array_equal(e["used"][:, :2].sum(1), frozen["limb_n"])
        and np.array_equal(e["used"][:, 2], frozen["head_reason"] == "ok")
        and np.array_equal(e["history"][:, 2].sum(1), frozen["head_reference_n"]),
        "BLCE reference disagreement",
    )
    for name in ("ext", "abs"):
        exact = np.where(e["face"], frozen["head_" + name], frozen["limb_" + name])
        need(
            np.array_equal(scores[name], exact, equal_nan=True),
            "Frozen BLCE score disagreement",
        )
    status = np.select(
        [
            ~rows["available"],
            (e["segment_reason"] == "nonfinite").any(1),
            ~e["used"].any(1),
        ],
        ["no_candidate", "nonfinite", "no_evidence"],
        default="finite",
    )
    need(not np.any(status == "nonfinite"), "Nonfinite BLCE length")
    return dict(
        rows,
        **e,
        **scores,
        evidence_status=status,
        **{"frozen_" + k: v for k, v in frozen.items()},
    )


def predict(ticket, name, method):
    return sor_stage.seal_stage(
        ticket, name, method, "blce", compute, version(), load_groups=sor_extra.groups
    )
