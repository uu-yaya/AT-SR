"""每个成员只构建一次 Fpre。按原布局同时封存 Fpre 和 Fpost。"""

import re
import numpy as np
from utils.io import save, sha, need
from .. import rmfm_contract as contract
from ..ofmr_contract import members
from ..pad_contract import arrays_id, attempt
from ..inputs.acceptance import compare
from . import rmfm
from .handoff import only, _serial


def predict(ticket, name):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    run = base / "runs" / name
    need(
        ticket.resolve() == ticket
        and ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
        and run.resolve() == run,
        "Invalid RMFM run",
    )
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as rec, _serial:
        doc, reg, digest = contract.public(ticket)
        index = list(members(doc))
        rec.update(
            schema=contract.SCHEMA,
            version=reg["version"],
            ticket=ticket.name,
            run=name,
            prepared_sha256=digest,
            expected=len(index),
        )
        rows = []
        for m in index:
            rec["current"] = m["token"]
            file = m["token"] + ".npz"
            z = contract.window(ticket.parent, m)
            with only(ticket.parent / file):
                values = rmfm.features(**z)
                compare(
                    "shared final state",
                    arrays_id({k: values[k] for k in z}),
                    m["state_id"],
                )
                features = {k: values[k] for k in ("human", "converted", "pre", "post")}
                need(
                    not np.shares_memory(features["pre"], features["post"]),
                    "Fpre must be independent",
                )
                identity = arrays_id(features)
            np.savez_compressed(run / file, **features)
            rows.append(dict(m, result=sha(run / file), result_id=identity))
        rec.pop("current")
        compare("RMFM version", contract.version(), reg["version"])
        save(run / "predictions.json", rows)
        save(
            run / "predictions_frozen.json",
            dict(rec, ok=True, actual=len(rows), sha256=sha(run / "predictions.json")),
        )
        seals = base / "seals"
        need(seals.resolve() == seals, "Unexpected RMFM seal location")
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(run / "predictions_frozen.json"))
    return run
