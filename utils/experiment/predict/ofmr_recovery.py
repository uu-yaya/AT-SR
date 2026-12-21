"""按方案分别封存。M-B 不读取 M-A，不以临时填补代替实际写回。"""

import re
import numpy as np
from utils.io import need, sha, save
from .. import recovery_contract as contract
from ..pad_contract import attempt, arrays_id
from . import ofmr
from .handoff import only, _serial


def predict(ticket, method, name):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.resolve() == ticket
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name),
        "Invalid recovery run",
    )
    run = base / "runs" / name
    need(run.resolve() == run, "Wrong recovery path")
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as rec, _serial:
        doc, reg, digest = contract.public(ticket)
        members = contract.members(doc, method)
        rec.update(
            schema=contract.SCHEMA,
            method=method,
            version=reg["version"],
            ticket=ticket.name,
            prepared_sha256=digest,
            expected=len(members),
            run=name,
        )
        rows = []
        for m in members:
            rec["current"] = m["token"]
            file = m["token"] + ".npz"
            data = contract.window(ticket.parent, m)
            with only(ticket.parent / file):
                result = ofmr.recover(data, data["xoff"], data["accepted"], method)
                result_id = arrays_id(result)
            np.savez_compressed(run / file, **dict(sorted(result.items())))
            rows.append(dict(m, result=sha(run / file), result_id=result_id))
        rec.pop("current")
        save(run / "predictions.json", rows)
        save(
            run / "predictions_frozen.json",
            dict(rec, actual=len(rows), ok=True, sha256=sha(run / "predictions.json")),
        )
        seals = base / "seals"
        need(seals.resolve() == seals, "Unexpected recovery seal location")
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(run / "predictions_frozen.json"))
    return run
