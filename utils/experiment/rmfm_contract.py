"""实验 3.2 只允许读取 M-B 的匿名终态与球轨迹。"""

import numpy as np
from utils.io import need, sha
from . import recovery_contract
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .pad_contract import ROOT, arrays, arrays_id, checked_json, checked_ref, key
from .predict.handoff import only

SCHEMA = "atsr.ofmr.rmfm.v1"
FIELDS = {"xrep", "valid", "remaining", "occupied", "ball"}


def version():
    paths = (
        "atsr/msfe/residual_missing_feature_masking.py",
        "models/mpgcn/dataset/utils.py",
        "utils/experiment/rmfm_contract.py",
        "utils/experiment/inputs/rmfm_stage.py",
        "utils/experiment/predict/rmfm.py",
        "utils/experiment/predict/rmfm_stage.py",
    )
    return dict(
        schema=SCHEMA,
        recovery=recovery_contract.version(),
        files={p: sha(ROOT / p) for p in paths},
    )


def public(ticket):
    base = ticket.parents[1]
    need(
        ticket.resolve() == ticket
        and ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.name == key(ticket.stem) + ".json",
        "Wrong RMFM ticket location",
    )
    expected = version()
    path = base / "prepared.ref"
    with only(path):
        digest = checked_ref(path)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
        need(
            reg.keys() == {"public_sha256", "private_sha256", "version"},
            "Invalid RMFM registration",
        )
        key(reg["private_sha256"])
        compare("RMFM version", reg["version"], expected)
    with only(ticket):
        doc = checked_json(ticket, reg["public_sha256"])
        need(
            doc.keys() == {"schema", "mode", "groups"}
            and doc["schema"] == SCHEMA
            and doc["mode"] == "Verify"
            and doc["groups"]
            and fingerprint(doc) == ticket.stem,
            "Invalid RMFM ticket",
        )
        size = doc["groups"][0]["expected"]
        tokens: set[str] = set()
        groups = set()
        for g in doc["groups"]:
            need(
                g.keys() == {"group", "expected", "members"}
                and key(g["group"]) not in groups
                and type(g["expected"]) is int
                and len(g["members"]) == g["expected"] == size > 0,
                "Invalid RMFM group",
            )
            groups.add(g["group"])
            for i, m in enumerate(g["members"]):
                need(
                    m.keys() == {"token", "position", "sha256", "state_id"}
                    and key(m["token"]) not in tokens
                    and type(m["position"]) is int
                    and i == m["position"],
                    "Invalid RMFM membership",
                )
                key(m["sha256"])
                key(m["state_id"])
                tokens.add(m["token"])
    return doc, reg, digest


def window(folder, m):
    path = folder / (m["token"] + ".npz")
    with only(path):
        z = arrays(path, m["sha256"])
        need(
            z.keys() == FIELDS
            and z["ball"].dtype.kind in "iuf"
            and z["ball"].shape == (20, 2)
            and np.isfinite(z["ball"]).all()
            and z["xrep"].dtype == np.float64,
            "Wrong RMFM fields",
        )
        compare("RMFM state", arrays_id(z), m["state_id"])
        for a in z.values():
            a.setflags(write=False)
    return z
