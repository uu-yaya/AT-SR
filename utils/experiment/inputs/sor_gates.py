"""根据输入用途签发独立的写回权限，只向预测端提供摘要。"""

from utils.io import sha
from ..pad_contract import checked_ref, checked_json, attempt
from . import sor_joint, sor_stage
from .build import fingerprint

METHODS = {"2.2B": ("limb", "full"), "2.3A1": ("retain", "full")}


def authorization(method, digest):
    return fingerprint(["gate", method, digest, sha(__file__)])


def prepare(experiment):
    ticket = sor_joint.prepare(experiment)
    if ticket.name == "plan.json":
        return ticket
    base = ticket.parents[1]
    digest = checked_ref(base / "prepared.ref")
    reg = checked_json(base / "prepared.json", digest)
    prepared = checked_json(base / "private.json", reg["private_sha256"])
    cfg = prepared["config"]
    methods = METHODS.get(cfg["purpose"])
    if methods:
        with attempt(base, "atsr-inputs") as rec:
            rec.update(config=cfg, stage="gate", methods=methods)
            sor_stage.check_source(prepared["source"])
            for method in methods:
                with (base / (method + ".ref")).open("x") as f:
                    f.write(authorization(method, digest) + "\n")
            with (base / "stage.ref").open("x") as f:
                f.write(fingerprint(["gate", digest]) + "\n")
    return ticket
