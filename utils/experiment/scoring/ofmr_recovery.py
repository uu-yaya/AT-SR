"""M-A 和 M-B 分别验封。先核公开结果的逐点配对，再复核私有来源和评价侧计数。"""

from pathlib import Path
from uuid import uuid4

import numpy as np
from utils.io import need, save, sha
from .. import recovery_contract as contract
from ..inputs import ofmr_recovery as preparation
from ..inputs.acceptance import compare
from ..pad_contract import checked_json, checked_ref, attempt, arrays, arrays_id
from ..predict.handoff import only, _serial
from ..predict.ofmr import compare_recovery
from . import ofmr_windows
from .ofmr_windows import validate, differences, measures, totals, evaluation


def unseal(runs, rec):
    base = runs[0].parents[1]
    seals: dict = {}
    rec["seals"] = seals
    indices: dict = {}
    for run in runs:
        need(
            run.parent == base / "runs"
            and run.resolve() == run
            and base.parent.name == "Verify",
            "Wrong recovery registration",
        )
        digest = checked_ref(base / "seals" / (run.name + ".ref"))
        seal = checked_json(run / "predictions_frozen.json", digest)
        method = seal["method"]
        need(
            seal["entry"] == "atsr-predict"
            and seal["ok"] is True
            and seal["run"] == run.name
            and seal["schema"] == contract.SCHEMA
            and seal["mode"] == "Verify"
            and method not in seals,
            "Unexpected or duplicate recovery seal",
        )
        ticket = base / "public" / seal["ticket"]
        need(ticket.parent == base / "public", "Wrong ticket")
        doc, reg, prepared = contract.public(ticket)
        compare("version", seal["version"], reg["version"])
        compare("registration", seal["prepared_sha256"], prepared)
        compare("shared ticket", ticket.name, rec.setdefault("ticket", ticket.name))
        members = contract.members(doc, method)
        rows = checked_json(run / "predictions.json", seal["sha256"])
        need(
            len(rows) == len(members) == seal["expected"] == seal["actual"],
            "Incomplete recovery seal",
        )
        indices[method] = {}
        for m, r in zip(members, rows, strict=True):
            compare(
                "recovery member",
                r,
                dict(m, result=r["result"], result_id=r["result_id"]),
            )
            indices[method][m["token"]] = r
        seals[method] = dict(seal=digest, run=str(run), members=len(members))
    rec.update(prepared_sha256=prepared, version=reg["version"])
    valid = {}
    inventory = contract.members(doc, "M-B" if "M-B" in indices else "M-A")
    rec["expected"] = len(inventory)
    for m in inventory:
        token = m["token"]
        rec.update(current=token, group=m["group"])
        z = contract.window(ticket.parent, m)
        results = {}
        index = {}
        for method, items in indices.items():
            if token not in items:
                continue
            row = items[token]
            path = Path(seals[method]["run"]) / (token + ".npz")
            with only(path):
                r = arrays(path, row["result"])
                compare("sealed recovery", arrays_id(r), row["result_id"])
            results[method] = r
            index[method] = dict(result=row["result"], result_id=row["result_id"])
        if len(results) == 2:
            diff = differences(results["M-A"], results["M-B"])
            if diff:
                rec["differences"] = {
                    k: dict(count=len(v), indices=v) for k, v in diff.items()
                }
                raise ValueError(f"Recovery mismatch {token}: {list(diff)}")
        for method, r in results.items():
            validate(z, z["xoff"], z["accepted"], method, r)
        if len(results) == 2:
            compare_recovery(results["M-A"], results["M-B"])
        valid[token] = dict(m, methods=index)
    rec.pop("current")
    rec.pop("group")
    return doc, reg, valid


def rebind(base, binding, doc, reg, rec):
    need(binding.absolute() == base / "private.json", "Wrong recovery binding")
    private = checked_json(binding.absolute(), reg["private_sha256"])
    need(
        private["entry"] == "atsr-inputs"
        and private["ok"] is True
        and private["schema"] == contract.SCHEMA
        and private["mode"] == "Verify"
        and private["public"] == rec["ticket"],
        "Wrong preparation",
    )
    record: dict = {}
    actual, source, cfg = preparation.snapshot(
        Path(private["upstream"]["run"]),
        Path(private["binding"]),
        base / "public",
        record,
        issue=False,
    )
    compare("upstream registration", record, private["upstream"])
    compare("P0 source", source, private["source"])
    compare("recovery authorization", actual, doc)
    rec.update(upstream=record, plan=source["plan"], batch=source["batch"])
    return source, cfg


def score(runs, binding, output_root=None):
    runs = [p.absolute() for p in runs]
    base = runs[0].parents[1]
    dest = (output_root or base / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema=contract.SCHEMA,
            verifier=sha(__file__),
            windows=sha(ofmr_windows.__file__),
            scope="synthetic-Verify",
            formal=False,
        )
        with _serial:
            doc, reg, valid = unseal(runs, rec)
        source, cfg = rebind(base, binding, doc, reg, rec)
        for info, truth, scales, _ in evaluation(source, cfg, rec, valid):
            token = info["token"]
            row = valid[token]
            row.update(info)
            with _serial:
                z = contract.window(base / "public", row)
            need(
                np.array_equal(
                    z["observed"], truth["reference_observed"] & ~truth["missing"]
                ),
                "P0 observation mismatch",
            )
            for method, details in row["methods"].items():
                path = Path(rec["seals"][method]["run"]) / (token + ".npz")
                details["counts"] = measures(
                    arrays(path, details["result"]), truth, scales
                )
            if len(row["methods"]) == 2:
                compare(
                    "GFR/UMR/NMEoff",
                    row["methods"]["M-A"]["counts"],
                    row["methods"]["M-B"]["counts"],
                )
        rounds = []
        for g in source["groups"]:
            clips = [v for v in valid.values() if v["group"] == g["group"]]
            if clips:
                values = {
                    k: totals([m["methods"][k]["counts"] for m in clips])
                    for k in clips[0]["methods"]
                }
                # 发现任何差异时 unseal 已保存实际索引并终止。仅成对项记零。
                diff = (
                    {key: dict(count=0, indices=[]) for key in ofmr_windows.PAIR_FIELDS}
                    if len(values) == 2
                    else None
                )
                rounds.append(
                    dict(g, clips=len(clips), methods=values, differences=diff)
                )
        rec.update(
            ok=True,
            members=list(valid.values()),
            actual=len(valid),
            paired=sum(len(m["methods"]) == 2 for m in valid.values()),
            rounds=rounds,
        )
        save(dest / "verification.json", rec)
    return dest / "verification.json"
