"""P4 上游封存。预测只打开当前匿名窗口，不接收条件、权重、标签或原始对照。"""

from pathlib import Path
import re
import numpy as np

from utils.io import need, save, sha
from .. import ofmr_contract as contract
from ..pad_contract import arrays, arrays_id, attempt
from . import pad_trace, sor, sor_gates
from .handoff import only, _serial


def compute(data):
    x = {k: data[k] for k in contract.FIELDS}
    clean = contract.measured(x)
    if data.keys() == contract.FIELDS:
        z = pad_trace.trace(clean, observed=x["observed"], occupied=x["occupied"])
        d = sor_gates.compute(z, sor.full_alarm(z), "full")
    else:
        z, d = contract.unpack(data, "pad_"), contract.unpack(data, "sor_")
        need(
            set(data) == contract.FIELDS | contract.pack(z, d).keys(),
            "Unexpected input fields",
        )
    return dict(contract.pack(z, d), **contract.restore(x, z, d))


def predict(ticket: Path, name: str):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        ticket.parent.name == "public"
        and ticket.resolve() == ticket
        and base.parent.name == "Verify"
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name),
        "Invalid OFMR run",
    )
    run = base / "runs" / name
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as rec, _serial:
        v = contract.version()
        doc, _, digest = contract.public(ticket, v)
        expected = sum(g["expected"] for g in doc["groups"])
        rec.update(
            schema=contract.PUBLIC,
            stage=contract.STAGE,
            version=v,
            ticket=ticket.name,
            prepared_sha256=digest,
            expected=expected,
        )
        rows = []
        for m in contract.members(doc):
            rec.update(current=m["token"])
            filename = m["token"] + ".npz"
            path = ticket.parent / filename
            with only(path):
                x = arrays(path, m["sha256"])
                for a in x.values():
                    a.setflags(write=False)
                result = compute(x)
                result_id = arrays_id(result)
            np.savez_compressed(run / filename, **dict(sorted(result.items())))
            rows.append(dict(m, result_id=result_id, result=sha(run / filename)))
        rec.pop("current")
        save(run / "predictions.json", rows)
        save(
            run / "predictions_frozen.json",
            dict(rec, actual=len(rows), sha256=sha(run / "predictions.json"), ok=True),
        )
        seals = base / "seals"
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(run / "predictions_frozen.json"))
    return run
