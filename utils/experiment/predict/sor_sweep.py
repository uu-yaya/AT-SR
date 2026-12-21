"""V10，固定同一片段的候选及证据，先确定六组写回掩码再写入独立副本。"""

import numpy as np
from atsr.sor.independent_temporal_reference_construction import apply_offsets
from atsr.sor.selective_candidate_gate import gate
from utils.io import sha
from ..pad_contract import ROOT
from . import sor_gates, sor_blce, sor_stage

MULTIPLIERS = (0.0, 0.5, 1.0, 1.5, 2.0)


def policies():
    full = sor_gates.rule("full")
    return [dict(full, threshold=full["threshold"] * k) for k in MULTIPLIERS] + [
        dict(method="G0")
    ]


def version():
    info = sor_gates.version("full")
    info.update(
        stage="sweep", scheme="sweep", multipliers=list(MULTIPLIERS), rules=policies()
    )
    for k in ("inputs", "predict"):
        p = f"utils/experiment/{k}/sor_sweep.py"
        info["implementation"][p] = sha(ROOT / p)
    return info


def compute(z, alarm, method):
    rows = sor_blce.compute(z, alarm, "BLCE")
    evidence = {
        k.removeprefix("frozen_"): v for k, v in rows.items() if k.startswith("frozen_")
    }
    outcomes = [gate(evidence, **rule) for rule in policies()]
    decision, branch = (np.stack(batch) for batch in zip(*outcomes))
    raw = z["raw"]
    accepted = np.zeros((len(outcomes), *alarm.shape), bool)
    accepted[:, alarm] = decision
    x = np.stack([apply_offsets(raw, rows, a) for a in decision])
    with np.errstate(invalid="ignore"):
        changed = np.linalg.norm(x - raw, axis=-1) > 1e-6
    return dict(
        rows,
        decision=decision,
        branch=branch,
        accepted=accepted,
        changed=changed,
        after_offsets=x,
        observed=z["observed"],
        occupied=z["occupied"],
    )


def predict(ticket, name):
    return sor_stage.seal_stage(ticket, name, "O-FB", "sweep", compute, version())
