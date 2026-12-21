"""两种恢复共用同一份匿名 Xoff 和 PAD 记录。授权以组为单位。"""

from pathlib import Path
from utils.io import need, sha
from . import ofmr_contract as upstream
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .pad_contract import ROOT, checked_json, checked_ref, key, arrays, arrays_id
from .predict.handoff import only

SCHEMA = "atsr.ofmr.recovery.v1"
METHODS = ("M-A", "M-B")
EXTRA = {"xoff", "accepted", "persons", "source_frames", "anchor", "ball"}


def version():
    paths = (
        "atsr/ofmr/post_offset_endpoint_sampler.py",
        "atsr/ofmr/residual_missing_tagger.py",
        "atsr/point_indices.py",
        "atsr/sor/reference_features.py",
        "utils/experiment/recovery_contract.py",
        "utils/experiment/inputs/ofmr_recovery.py",
        "utils/experiment/predict/ofmr_recovery.py",
    )
    return dict(
        schema=SCHEMA,
        upstream=upstream.version(),
        files={s: sha(ROOT / s) for s in paths},
    )


def public(ticket: Path):
    base = ticket.parents[1]
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.resolve() == ticket
        and ticket.name == key(ticket.stem) + ".json",
        "Wrong recovery location",
    )
    v = version()
    path = base / "prepared.ref"
    with only(path):
        digest = checked_ref(path)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
        need(
            reg.keys() == {"public_sha256", "private_sha256", "version"},
            "Unexpected recovery registration",
        )
        key(reg["private_sha256"])
        compare("recovery version", reg["version"], v)
    with only(ticket):
        doc = checked_json(ticket, reg["public_sha256"])
        need(
            doc.keys() == {"schema", "mode", "groups"}
            and doc["schema"] == SCHEMA
            and doc["mode"] == "Verify"
            and fingerprint(doc) == ticket.stem
            and doc["groups"],
            "Bad recovery ticket",
        )
        seen: set[str] = set()
        groups = set()
        size = doc["groups"][0]["expected"]
        for g in doc["groups"]:
            need(
                g.keys() == {"group", "expected", "members", "paired"}
                and key(g["group"]) not in groups
                and type(g["paired"]) is bool
                and type(g["expected"]) is int
                and len(g["members"]) == size == g["expected"] > 0,
                "Invalid recovery group",
            )
            groups.add(g["group"])
            for i, m in enumerate(g["members"]):
                need(
                    m.keys() == {"token", "position", "sha256", "window_id"}
                    and key(m["token"]) not in seen
                    and type(m["position"]) is int
                    and m["position"] == i,
                    "Recovery order mismatch",
                )
                key(m["sha256"])
                key(m["window_id"])
                seen.add(m["token"])
    return doc, reg, digest


def members(doc, method):
    need(method in METHODS, "Unknown recovery method")
    rows = list(
        upstream.members(
            {"groups": [g for g in doc["groups"] if method == "M-B" or g["paired"]]}
        )
    )
    need(rows, "M-A requires experiment 3.1")
    return rows


def window(folder, m):
    path = folder / (m["token"] + ".npz")
    with only(path):
        data = arrays(path, m["sha256"])
        need(data.keys() == upstream.PADS | EXTRA, "Invalid recovery fields")
        compare("recovery window", arrays_id(data), m["window_id"])
        for a in data.values():
            a.setflags(write=False)
    return data
