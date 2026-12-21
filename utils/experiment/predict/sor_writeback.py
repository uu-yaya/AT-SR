"""复用完整 SCG 封存结构，同一候选另存 G0 全写。"""

import numpy as np
from atsr.sor.independent_temporal_reference_construction import apply_offsets
from atsr.sor.selective_candidate_gate import gate
from utils.io import sha
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import ROOT, checked_ref
from . import sor_blce, sor_gates, sor_stage, sor_extra
from .handoff import only

ALL_KEYS = frozenset(("all_accepted", "all_changed", "all_after_offsets"))


def version():
    v = sor_gates.version("full")
    v.update(stage="writeback", comparison="G0")
    for key in ("predict", "inputs"):
        path = f"utils/experiment/{key}/sor_writeback.py"
        v["implementation"][path] = sha(ROOT / path)
    return v


def groups(ticket):
    data, digest, reg = sor_extra.groups(ticket)
    expected = fingerprint(
        [digest, sha(ROOT / "utils/experiment/inputs/sor_writeback.py")]
    )
    path = ticket.parents[1] / "writeback.ref"
    with only(path):
        compare("writeback permission", checked_ref(path), expected)
    return data, digest, reg


def compute(z, alarm, method):
    rows = sor_blce.compute(z, alarm, "BLCE")
    chosen, _ = gate({"available": rows["available"]}, "G0")
    full = sor_gates.write(z, rows, "full")
    raw = z["raw"]
    x = apply_offsets(raw, rows, chosen)
    mask = np.zeros_like(alarm)
    mask[alarm] = chosen
    with np.errstate(invalid="ignore"):
        modified = np.linalg.norm(x - raw, axis=-1) > 1e-6
    return dict(full, all_accepted=mask, all_changed=modified, all_after_offsets=x)


def predict(ticket, name):
    return sor_stage.seal_stage(
        ticket, name, "O-FB", "writeback", compute, version(), load_groups=groups
    )
