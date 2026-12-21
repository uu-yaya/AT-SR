"""2.3 A2。原输入入口仍可单查子集，阈值核验只授权完整验证矩阵。"""

from utils.io import need
from . import sor_gates, sor_stage
from .build import fingerprint
from ..pad_contract import checked_ref, checked_json, attempt

PURPOSE = "2.3A2"


def complete(prepared):
    cfg = prepared["config"]
    need(
        cfg["purpose"] == PURPOSE
        and cfg["split"] == "validation"
        and cfg["scope"] in ("registered-Verify", "synthetic-Verify"),
        "Invalid sweep scope",
    )
    actual = [(g["condition"], g["draw"]) for g in prepared["source"]["groups"]]
    expected = {("C0", None)} | {(c, i) for c in ("C3", "C4", "C5") for i in (1, 2, 3)}
    return len(actual) == len(expected) and set(actual) == expected


def prepare(experiment):
    ticket = sor_gates.prepare(experiment)
    if ticket.name == "plan.json":
        return ticket
    base = ticket.parents[1]
    digest = checked_ref(base / "prepared.ref")
    reg = checked_json(base / "prepared.json", digest)
    prepared = checked_json(base / "private.json", reg["private_sha256"])
    if prepared["config"]["purpose"] == PURPOSE and complete(prepared):
        with attempt(base, "atsr-inputs") as rec:
            rec.update(config=prepared["config"], stage="sweep")
            sor_stage.check_source(prepared["source"])
            with (base / "stage.ref").open("x") as f:
                f.write(fingerprint(["sweep", digest]) + "\n")
    return ticket
