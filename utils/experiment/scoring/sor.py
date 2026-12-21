"""先核对 P3 预测封存，随后按 P0 和 P2 重建分组、逐件比较。"""

import codecs
from pathlib import Path

from utils.io import need, sha
from . import sor_receipt
from ..inputs import sor as preparation
from ..inputs.sor_stage import check_source
from ..inputs.acceptance import compare
from ..pad_contract import attempt, checked_json, checked_ref, key
from ..predict import sor as prediction
from ..predict.handoff import _serial


def unseal(run):
    base = run.parent.parent
    digest = checked_ref(base / "seals" / (run.name + ".ref"))
    seal = checked_json(run / "predictions_frozen.json", digest)
    need(
        seal["entry"] == "atsr-predict"
        and seal["mode"] == "Verify"
        and seal["schema"] == preparation.SCHEMA
        and seal["ok"] is True
        and seal["run"] == run.name,
        "Invalid SOR seal",
    )
    compare("prediction version", seal["implementation"], sha(prediction.__file__))
    index = checked_json(run / "predictions.json", seal["sha256"])
    ticket = base / "public" / (key(seal["public"]) + ".json")
    with _serial:
        codecs.lookup("cp437")
        groups, binding, reg = prediction.public_groups(ticket)
        compare("P3 input identity", seal["preparation_sha256"], binding)
        compare("detector", seal["detector"], reg["detector"])
        count = sum(g["expected"] for g in groups)
        compare("expected count", seal["expected"], count)
        compare("actual count", seal["actual"], count)
        compare(
            "P3 index",
            index,
            prediction.inventory(
                ticket, groups, reg["detector"]["parameters"]["threshold"], {}
            ),
        )
    return digest, index, groups, reg


def verify(run, private):
    base = run.parent.parent
    need(
        run.parent.name == "runs"
        and run.resolve() == run
        and base.parent.name == "Verify"
        and private == base / "private.json",
        "Wrong SOR run or private binding",
    )
    digest, index, groups, reg = unseal(run)
    prepared = bind(private, groups, reg)
    check_source(prepared["source"])
    return digest, index, prepared


def bind(private, groups, reg):
    """核对完整公开封存之后，才打开本次评分绑定。"""
    prepared = checked_json(private, reg["private_sha256"])
    need(
        prepared["entry"] == "atsr-inputs"
        and prepared["schema"] == preparation.SCHEMA
        and prepared["mode"] == "Verify"
        and prepared["ok"] is True,
        "Invalid SOR preparation",
    )
    compare("registration", prepared["public"], reg["public"])
    compare("preparation", prepared["implementation"], reg["implementation"])
    expected, source_ref = preparation.source(prepared["config"])
    compare("P3 source binding", prepared["source"], source_ref)
    compare("P3 group order", groups, expected)
    return prepared


def score(run: Path, private: Path, output_root=None, comparison=None):
    run = run.absolute()
    private = private.absolute()
    base = run.parent.parent
    need(
        run.is_dir()
        and run.resolve() == run
        and run.parent.name == "runs"
        and base.parent.name == "Verify"
        and (base / "scores").resolve() == base / "scores",
        "Expected a SOR Verify run",
    )
    dest = sor_receipt.destination(run, output_root)
    with attempt(dest, "atsr-score") as record:
        digest, index, prepared = verify(run, private)
        rounds = []
        for g in prepared["source"]["groups"]:
            rows = [m for m in index if m["group"] == g["group"]]
            rounds.append(
                dict(
                    g,
                    clips=len(rows),
                    alarms=sum(r["alarms"] for r in rows),
                    no_alarm=sum(r["alarms"] == 0 for r in rows),
                    filled=sum(r["filled"] for r in rows),
                )
            )
        path = dest / "verification.json"
        return sor_receipt.publish(
            path,
            dict(
                record,
                schema=preparation.SCHEMA,
                ok=True,
                formal=False,
                implementation=sha(__file__),
                run=str(run),
                seal_sha256=digest,
                source=prepared["source"],
                config=prepared["config"],
                public=prepared["public"],
                actual=len(index),
                rounds=rounds,
            ),
            comparison,
        )
