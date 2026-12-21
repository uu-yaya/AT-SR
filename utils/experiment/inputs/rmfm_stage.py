"""投影已验封的 M-B。原值、终态与球来自同一成员，私有信息留在准备端。"""

from uuid import uuid4
import numpy as np
from utils.io import save, sha, need
from .. import rmfm_contract as contract
from ..pad_contract import arrays_id, attempt
from ..predict.handoff import _serial
from ..scoring import ofmr_review
from .acceptance import compare
from .build import fingerprint


def snapshot(run, binding, folder, record, *, issue):
    selection = ofmr_review.select([run], binding, record, "3.2")
    base, _, _, groups, rows = selection
    result = []
    for g in groups:
        items = []
        for m in sorted(
            (m for m in rows.values() if m["group"] == g["group"]),
            key=lambda x: x["position"],
        ):
            record["current"] = m["token"]
            z, res = ofmr_review.load(base, record, m)
            b = res["M-B"]
            data = dict(
                xrep=b["coordinates"],
                valid=b["post_valid"],
                remaining=b["M_remain"],
                occupied=z["occupied"],
                ball=z["ball"],
            )
            file = folder / (m["token"] + ".npz")
            if issue:
                np.savez_compressed(file, **dict(sorted(data.items())))
            need(file.resolve() == file, "Unexpected RMFM input location")
            row = dict(
                token=m["token"],
                position=m["position"],
                sha256=sha(file),
                state_id=arrays_id(data),
            )
            with _serial:
                contract.window(folder, row)
            items.append(row)
        result.append(dict(group=g["group"], expected=len(items), members=items))
    record.pop("current")
    return dict(schema=contract.SCHEMA, mode="Verify", groups=result), selection


def upstream(rec):
    return {
        k: rec[k]
        for k in (
            "seals",
            "prepared_sha256",
            "ticket",
            "version",
            "expected",
            "batch",
            "plan",
        )
    }


def prepare(run, binding, output_root):
    base = output_root.resolve() / "workdir/rmfm/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        rec.update(
            schema=contract.SCHEMA,
            run=str(run.absolute()),
            binding=str(binding.absolute()),
            recovery={},
        )
        version = contract.version()
        doc, _ = snapshot(run, binding, folder, rec["recovery"], issue=True)
        ticket = folder / (fingerprint(doc) + ".json")
        save(ticket, doc)
        compare("preparation version", contract.version(), version)
        save(base / "private.json", dict(rec, ok=True, public=ticket.name))
        save(
            base / "prepared.json",
            dict(
                version=version,
                public_sha256=sha(ticket),
                private_sha256=sha(base / "private.json"),
            ),
        )
        (base / "prepared.ref").write_text(sha(base / "prepared.json"))
    return ticket
