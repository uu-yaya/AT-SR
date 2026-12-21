"""先验完整公开封存，再回到私有来源核对当前登记。此处不调用预测或计算效果。"""

from pathlib import Path
from uuid import uuid4

from utils.io import need, save, sha
from .. import ofmr_contract as contract
from ..inputs import ofmr_input
from ..inputs.build import fingerprint
from ..inputs.acceptance import compare
from ..pad_contract import checked_json, checked_ref, arrays, arrays_id, attempt
from ..predict.handoff import only, _serial
from . import sor_gates


def inspect(x, result):
    z = contract.unpack(result, "pad_")
    d = contract.unpack(result, "sor_")
    contract.recovery_args(x, result)
    need(
        result.keys() == contract.pack(z, d).keys() | {"alarm", "xoff", "converted"},
        "Unexpected P4 result",
    )
    sor_gates.check(z, result["alarm"], d, "full")
    old = {k: v for k, v in x.items() if k not in contract.FIELDS}
    if old:
        compare("reused full SOR", arrays_id(contract.pack(z, d)), arrays_id(old))
    return dict(
        reused=bool(old),
        accepted=int(d["accepted"].sum()),
        changed=int(d["changed"].sum()),
        converted=int(result["converted"].sum()),
        missing=int(z["explicit_missing"].sum()),
    )


def unseal(run, rec):
    base = run.parents[1]
    need(
        run.parent.name == "runs"
        and base.parent.name == "Verify"
        and run.resolve() == run,
        "Expected OFMR Verify run",
    )
    seal = checked_ref(base / "seals" / (run.name + ".ref"))
    frozen = checked_json(run / "predictions_frozen.json", seal)
    need(
        frozen["schema"] == contract.PUBLIC
        and frozen["entry"] == "atsr-predict"
        and frozen["stage"] == contract.STAGE
        and frozen["mode"] == "Verify"
        and frozen["ok"] is True,
        "Invalid P4 seal",
    )
    v = contract.version()
    compare("P4 prediction version", frozen["version"], v)
    ticket = base / "public" / frozen["ticket"]
    need(ticket.parent == base / "public", "Invalid P4 public location")
    doc, reg, digest = contract.public(ticket, v)
    compare("prepared registration", frozen["prepared_sha256"], digest)
    rows = checked_json(run / "predictions.json", frozen["sha256"])
    members = list(contract.members(doc))
    need(
        len(members) == len(rows) == frozen["actual"] == frozen["expected"],
        "Incomplete P4 seal",
    )
    rec.update(
        expected=len(rows), seal=seal, version=v, run=str(run), prepared_sha256=digest
    )
    verified = []
    for m, r in zip(members, rows, strict=True):
        rec.update(current=m["token"])
        compare(
            "sealed member", r, dict(m, result=r["result"], result_id=r["result_id"])
        )
        filename = m["token"] + ".npz"
        src = ticket.parent / filename
        with only(src):
            x = arrays(src, m["sha256"])
        path = run / filename
        with only(path):
            result = arrays(path, r["result"])
            compare("result", arrays_id(result), r["result_id"])
            fields = inspect(x, result)
        verified.append(dict(r, **fields))
    rec.pop("current")
    return doc, reg, verified


def rebind(base, binding, doc, reg, rec):
    need(binding.absolute() == base / "private.json", "Wrong private binding")
    private = checked_json(binding.absolute(), reg["private_sha256"])
    need(
        private["entry"] == "atsr-inputs"
        and private["mode"] == "Verify"
        and private["ok"] is True
        and private["schema"] == ofmr_input.SCHEMA,
        "Unexpected input purpose",
    )
    compare("private ticket", private["public"], fingerprint(doc) + ".json")
    # 回执外层声明由 snapshot 核对。内层配置也必须属于同一合成批次，
    # 否则不能把公开预测用于评分或继续投影到下一阶段。
    config = private["config"]
    receipt = checked_json(Path(config["batch_receipt"]), config["batch_sha256"])
    spec = receipt["config"]
    p0 = spec["p0"]
    compare("P0 batch purpose.schema", spec["schema"], "atsr.experiment.v2")
    compare("P0 batch purpose.mode", p0["mode"], "Verify")
    compare("P0 batch purpose.splits", p0["splits"], [config["split"]])
    need(
        len({"observations", "fixture"}.intersection(p0)) == 1,
        "P0 batch purpose requires exactly one synthetic source",
    )
    actual, source = ofmr_input.snapshot(
        config, base / "public", rec, issue=False
    )
    compare("current P0/P3", source, private["source"])
    compare("current groups", actual, doc)
    return source


def score(run, binding, output_root=None):
    run = run.absolute()
    base = run.parents[1]
    output = (output_root or base / "scores") / uuid4().hex
    output.mkdir(parents=True)
    with attempt(output, "atsr-score") as rec:
        rec.update(schema=contract.PUBLIC, stage=contract.STAGE, verifier=sha(__file__))
        with _serial:
            doc, reg, verified = unseal(run, rec)
        source = rebind(base, binding, doc, reg, rec)
        need(
            rec["expected"] == len(verified)
            and rec["reused"] == sum(m["reused"] for m in verified),
            "Incomplete OFMR handoff",
        )
        rec.update(
            ok=True,
            scope="synthetic-Verify",
            formal=False,
            actual=len(verified),
            members=verified,
            groups=source["groups"],
            batch=source["batch"],
            plan=source["plan"],
            totals={
                k: sum(m[k] for m in verified)
                for k in ("accepted", "changed", "converted", "missing")
            },
        )
        save(output / "verification.json", rec)
    return output / "verification.json"
