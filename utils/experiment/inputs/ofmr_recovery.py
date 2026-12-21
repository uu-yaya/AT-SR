"""验封完整 SOR，按原组顺序投影恢复所需的匿名窗口。"""

from uuid import uuid4
import numpy as np
from utils.io import need, save, sha
from .. import ofmr_contract as upstream, recovery_contract as contract
from ..pad_contract import arrays, arrays_id, attempt, checked_json
from ..predict.handoff import _serial
from ..scoring import ofmr_upstream
from .acceptance import compare
from .build import fingerprint
from .ofmr_source import PLAN, plan


def verified(run, binding, rec):
    with _serial:
        doc, reg, rows = ofmr_upstream.unseal(run, rec)
    src = ofmr_upstream.rebind(run.parents[1], binding, doc, reg, rec)
    cfg = checked_json(binding.absolute(), reg["private_sha256"])["config"]
    need(
        rec["expected"] == len(rows)
        and rec["reused"] == sum(r["reused"] for r in rows),
        "Incomplete recovery source",
    )
    return doc, src, cfg, {r["token"]: r for r in rows}


def load(run, m):
    file = m["token"] + ".npz"
    x = arrays(run.parents[1] / "public" / file, m["sha256"])
    result = arrays(run / file, m["result"])
    compare("full SOR", arrays_id(result), m["result_id"])
    z, y, take = upstream.recovery_args(x, result)
    return dict(
        z,
        xoff=y,
        accepted=take,
        persons=x["persons"],
        source_frames=x["frames"],
        anchor=x["anchor"],
        ball=x["ball"],
    )


def snapshot(run, binding, folder, rec, *, issue):
    doc, src, cfg, rows = verified(run, binding, rec)
    eligible = plan(
        dict(schema=PLAN, adapter=cfg["adapter"], mode=cfg["mode"], experiments=["3.1"])
    )["requests"]
    pairs = {
        g["group"]
        for g in src["groups"]
        if "3.1" in src["plan"]["experiments"]
        and dict(condition=g["condition"], draw=g["draw"]) in eligible
    }
    groups = []
    for g in doc["groups"]:
        members = []
        for item in g["members"]:
            token = item["token"]
            rec["current"] = token
            data = load(run, rows[token])
            path = folder / (token + ".npz")
            if issue:
                np.savez_compressed(path, **dict(sorted(data.items())))
            need(path.resolve() == path, "Wrong recovery input location")
            digest = sha(path)
            identity = arrays_id(data)
            compare("projected window", arrays_id(arrays(path, digest)), identity)
            members.append(dict(item, sha256=digest, window_id=identity))
        groups.append(dict(g, paired=g["group"] in pairs, members=members))
    rec.pop("current")
    return dict(schema=contract.SCHEMA, mode="Verify", groups=groups), src, cfg


def prepare(run, binding, output_root):
    run = run.absolute()
    base = output_root.resolve() / "workdir/recovery/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        rec.update(schema=contract.SCHEMA, upstream={}, binding=str(binding.absolute()))
        version = contract.version()
        doc, src, _ = snapshot(run, binding, folder, rec["upstream"], issue=True)
        ticket = folder / (fingerprint(doc) + ".json")
        save(ticket, doc)
        save(base / "private.json", dict(rec, ok=True, source=src, public=ticket.name))
        save(
            base / "prepared.json",
            dict(
                public_sha256=sha(ticket),
                private_sha256=sha(base / "private.json"),
                version=version,
            ),
        )
        (base / "prepared.ref").write_text(sha(base / "prepared.json"))
    return ticket
