"""V09 固定 O-FB 候选和 G2，按指定的骨段范围及后备规则一次写回。"""

import numpy as np

from atsr.pipeline import _config
from atsr.sor.independent_temporal_reference_construction import apply_offsets
from atsr.sor.selective_candidate_gate import gate
from utils.io import sha, need
from ..inputs.sor_gates import authorization
from ..inputs.acceptance import compare
from ..pad_contract import checked_ref, ROOT
from .handoff import only
from . import sor, sor_blce, sor_stage

METHODS = ("limb", "full", "retain")


def rule(method):
    need(method in METHODS, "Unknown SCG policy")
    cfg = _config()["gate"]
    need(
        cfg["method"] == "G2"
        and cfg["fallback"] == "F3"
        and cfg["no_virtual"] == "F1"
        and cfg["comparison"] == "strictly_greater",
        "Wrong frozen gate",
    )
    return dict(
        method=cfg["method"],
        threshold=cfg["threshold"],
        fallback="F1" if method == "limb" else cfg["fallback"],
        no_virtual="F2" if method == "retain" else cfg["no_virtual"],
    )


def version(method):
    info = sor_blce.version()
    info.update(stage="gate", scheme=method, rule=rule(method))
    for p in (
        "atsr/sor/selective_candidate_gate.py",
        "utils/experiment/inputs/sor_gates.py",
        "utils/experiment/predict/sor_gates.py",
    ):
        info["implementation"][p] = sha(ROOT / p)
    return info


def permission(base, method, digest):
    need(method in METHODS, "Unknown SCG policy")
    path = base / (method + ".ref")
    need(path.is_file(), "Missing gate permission")
    expected = authorization(method, digest)
    with only(path):
        compare("gate permission", checked_ref(path), expected)


def write(z, rows, method):
    evidence = {
        k.removeprefix("frozen_"): v for k, v in rows.items() if k.startswith("frozen_")
    }
    decision, branch = gate(evidence, **rule(method))
    raw = z["raw"]
    x = apply_offsets(raw, rows, decision)
    accepted = np.zeros_like(z["observed"])
    accepted[tuple(rows["idx"][:, 1:].T)] = decision
    with np.errstate(invalid="ignore"):
        changed = np.linalg.norm(x - raw, axis=-1) > 1e-6
    need(
        not np.any(accepted & ~z["observed"]) and not np.any(changed & ~accepted),
        "Invalid Xoff target",
    )
    return dict(
        rows,
        scheme=np.asarray(method),
        decision=decision,
        branch=branch,
        has_evidence=np.isin(branch, ("limb", "head_shoulders")),
        after_offsets=x,
        accepted=accepted,
        changed=changed,
        observed=z["observed"],
        occupied=z["occupied"],
    )


def compute(z, alarm, method):
    return write(z, sor_blce.compute(z, alarm, "BLCE"), method)


def predict(ticket, name, method):
    def groups(path):
        result = sor.public_groups(path)
        permission(path.parents[1], method, result[1])
        return result

    def evaluate(z, alarm, candidate_method):
        return compute(z, alarm, method)

    # 旧封存中的 method 标识候选构造方式，写回方案单列在 version.scheme 和成员 scheme。
    return sor_stage.seal_stage(
        ticket, name, "O-FB", "gate", evaluate, version(method), load_groups=groups
    )
