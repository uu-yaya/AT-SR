"""V06 只评价完整 ITRC 候选。左右两列为四肢邻边，末列为头肩虚拟骨段。"""

import numpy as np

from atsr.pipeline import _config
from atsr.sor.bone_length_consistency_evaluation import candidate_evidence
from ..sor_evidence import segments, reductions
from utils.io import need, sha
from ..pad_contract import ROOT
from . import sor_stage, sor_candidates, sor_extra


def version(grouped=False):
    info = sor_stage.version("blce")
    info["threshold_diagnostic"] = _config()["gate"]["threshold"]
    for path in (
        "utils/experiment/sor_evidence.py",
        "atsr/sor/bone_length_consistency_evaluation.py",
        "utils/experiment/predict/sor_blce.py",
    ):
        info["implementation"][path] = sha(ROOT / path)
    return scope(info, grouped)


def scope(info, grouped):
    if grouped:
        for path in (
            "utils/experiment/predict/sor_extra.py",
            "utils/experiment/inputs/sor_joint.py",
            "utils/experiment/inputs/sor_extra.py",
        ):
            info["implementation"][path] = sha(ROOT / path)
    return info


def seal(ticket, name, method, stage, evaluate, version_of, load):
    # 先校验公开登记，再从同一快照决定是否绑定补充来源。预测不读取用途或条件。
    dependencies: dict = {}

    def registered(path):
        groups, digest, reg = load(path)
        dependencies.update(version_of(reg.get("schema") == sor_extra.PUBLIC))
        return groups, digest, reg

    return sor_stage.seal_stage(
        ticket, name, method, stage, evaluate, dependencies, load_groups=registered
    )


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
    return seal(ticket, name, method, "blce", compute, version, sor_extra.groups)
