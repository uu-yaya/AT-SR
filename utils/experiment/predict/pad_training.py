"""仅使用公开训练观测标定。复用只需核对封存，不再加载训练原包。"""

import codecs
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from atsr.pad import get_parameters
from utils.io import need, save, sha
from utils.readers import pad_training as profiles
from ..inputs import pad_training as source
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import (
    checked_ref,
    attempt,
    checked_json,
    checked_bytes,
    key,
    detector,
)
from . import calibration, pad
from .handoff import _serial, only


def context(adapter):
    return dict(
        profile=profiles.calibration_profile(adapter),
        detector=detector("B"),
        algorithm="numpy.quantile linear (n-1)*(1-alpha)",
        precision="float64",
        sample="eligible centres, nonpeak=0 only in calibration",
        split="train",
        condition="C0",
        draw=None,
        seed=None,
        versions={
            p.name if p.name != "pad_training.py" else p.parent.name: sha(p)
            for p in map(
                Path,
                (__file__, calibration.__file__, source.__file__, profiles.__file__),
            )
        },
    )


def registration(base, digest, sealed):
    """只读三份摘要记录。标定依据和已封存的公开清单都须指向同一准备结果。"""
    anchor = base / "training.sha256"
    with only(anchor):
        version = key(anchor.read_text().strip())
        if sealed is not None:
            compare(
                "training registration digest", version, sealed["registration_sha256"]
            )
    ref = base / "training.ref"
    with only(ref):
        raw = ref.read_bytes()
        need(
            sha256(raw).hexdigest() == version, "Training registration digest mismatch"
        )
        reg = json.loads(raw)
        need(
            isinstance(reg, dict) and set(reg) == {"public", "preparation"},
            "Unexpected training registration fields",
        )
        compare("ticket digest", digest, reg["public"])
        preparation = key(reg["preparation"])
        if sealed is not None:
            compare("preparation digest", preparation, sealed["preparation_sha256"])
            compare("public digest", digest, sealed["public_sha256"])
    path = base / "prepared.json"
    with only(path):
        binding = checked_json(path, preparation)
        need(
            isinstance(binding, dict) and set(binding) == {"public", "private"},
            "Unexpected preparation registration fields",
        )
        compare("prepared registration", binding["public"], digest)
        key(binding["private"])
    return dict(
        public_sha256=digest,
        preparation_sha256=preparation,
        registration_sha256=version,
    )


def public(ticket, sealed=None):
    base = ticket.parents[1]
    need(
        ticket.resolve() == ticket
        and ticket.parent.name == "public"
        and base.parent.name == "Verify",
        "Expected a training ticket",
    )
    with only(ticket):
        data = ticket.read_bytes()
        doc = json.loads(data)
    need(
        doc["schema"] == source.TRAIN
        and doc["mode"] == "Verify"
        and doc["scope"] in ("registered-Verify", "synthetic-Verify")
        and set(doc)
        == {"schema", "mode", "scope", "adapter", "profile", "implementation", "inputs"}
        and key(ticket.stem) == fingerprint(doc),
        "Wrong training ticket",
    )
    reg = registration(base, sha256(data).hexdigest(), sealed)
    profile = profiles.calibration_profile(doc["adapter"])
    compare("training profile", doc["profile"], profile["sha256"])
    compare("preparation code", doc["implementation"], sha(source.__file__))
    items = doc["inputs"]
    need(
        items and len({key(x["token"]) for x in items}) == len(items),
        "Empty or duplicate training member",
    )
    for x in items:
        need(set(x) == {"token", "sha256"}, "Unexpected training metadata")
        key(x["sha256"])
    return doc, reg


def check_reference(ticket, common, joints, profile, scope):
    g = get_parameters("PAD-G").threshold
    j = get_parameters("PAD-J").threshold
    with only(ticket):
        return calibration.reference_check(common, joints, profile, scope, g, j)


def fit(ticket, name):
    need(
        name and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name),
        "Provide a new --run-name",
    )
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        base.resolve() == base
        and base.parent.name == "Verify"
        and ticket.parent.name == "public",
        "Invalid training root",
    )
    run = base / "calibration" / name
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as record, _serial:
        codecs.lookup("cp437")
        record.update(schema=source.SCHEMA, run=name)
        doc, reg = public(ticket)
        record.update(reg, ticket_id=ticket.stem)
        digest = reg["public_sha256"]
        ctx = context(doc["adapter"])
        profile = ctx["profile"]
        inputs = doc["inputs"]
        record.update(scope=doc["scope"], contract=ctx, expected=len(inputs))
        size = len(profile["joints"])
        traces = []
        rows = []
        for item in inputs:
            token = item["token"]
            record["current"] = token
            row = pad.one(ticket.parent, item, run, "B")
            path = run / (token + ".npz")
            with only(path), np.load(path, allow_pickle=False) as trace:
                traces.append(
                    tuple(trace[k].reshape(-1, size) for k in ("score", "can", "peak"))
                )
            rows.append(row)
        record.pop("current")
        score, can, peak = (np.concatenate(x) for x in zip(*traces))
        del traces
        with only(ticket):
            common, joints = calibration.thresholds(score, can, peak, profile)
        checks = check_reference(ticket, common, joints, profile, doc["scope"])
        index = run / "predictions.json"
        save(index, rows)
        gates = {}
        decisions = {}
        for strategy, values in [("G", common), ("J", joints)]:
            if checks[strategy] == "blocked":
                continue
            # 逐点登记判定。评分只消费已封存的 G 目标档，不再选择阈值。
            folder = run / "decisions"
            folder.mkdir(exist_ok=True)
            decision = folder / (strategy + ".npz")
            with only(ticket):
                cutoffs = np.asarray([v["threshold"] for v in values])
                if strategy == "G":
                    marked = {
                        f"g{i}": calibration.alarms(score, peak, cutoff)
                        for i, cutoff in enumerate(cutoffs)
                    }
                    for i in range(1, len(cutoffs)):
                        need(
                            not (marked[f"g{i - 1}"] & ~marked[f"g{i}"]).any(),
                            "Global alarms not nested",
                        )
                    compare(
                        "G alarms",
                        [int(x.sum()) for x in marked.values()],
                        [v["alarms"] for v in values],
                    )
                else:
                    marked = {"j": calibration.alarms(score, peak, cutoffs)}
                    compare(
                        "J alarms",
                        marked["j"].sum(0).tolist(),
                        [v["alarms"] for v in values],
                    )
            np.savez_compressed(decision, **marked)
            decisions[strategy] = sha(decision)
        # 通过全部计算检查后才导出对应参数。回调失败不能留下可误取的参数文件。
        for strategy, values in [("G", common), ("J", joints)]:
            if strategy not in decisions:
                continue
            link = run / (strategy + ".json")
            save(
                link,
                dict(
                    strategy=strategy,
                    thresholds=[r["threshold"] for r in values],
                    alpha=[r["alpha"] for r in values],
                    scope=doc["scope"],
                    mode="Verify",
                    unit=profile["unit"],
                    version=fingerprint([ctx, digest, sha(index), strategy, values]),
                ),
            )
            gates[strategy] = sha(link)
        receipt = run / "calibration.json"
        save(
            receipt,
            dict(
                record,
                ok=True,
                actual=len(rows),
                predictions=sha(index),
                joints=joints,
                checks=checks,
                parameters=gates,
                decisions=decisions,
                **{"global": common},
            ),
        )
        seals = base / "seals"
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(receipt) + "\n")
        return run


def unseal(run, record):
    # 与标定共用进程内串行审计，评分只在该作用域退出后关联私有映射。
    with _serial:
        return _unseal(run, record)


def _unseal(run, record):
    base = run.parent.parent
    need(
        run.resolve() == run
        and run.parent.name == "calibration"
        and base.parent.name == "Verify",
        "Invalid training run",
    )
    seal = checked_ref(base / "seals" / (run.name + ".ref"))
    doc = checked_json(run / "calibration.json", seal)
    record.update(schema=source.SCHEMA, seal=seal, scope=doc["scope"], run=str(run))
    need(
        doc["ok"] is True
        and doc["run"] == run.name
        and doc["mode"] == "Verify"
        and doc["schema"] == source.SCHEMA
        and doc["scope"] in ("registered-Verify", "synthetic-Verify"),
        "Invalid training seal",
    )
    ticket = base / "public" / (key(doc["ticket_id"]) + ".json")
    roster, _ = public(ticket, doc)
    compare("training scope", roster["scope"], doc["scope"])
    profile = doc["contract"]["profile"]
    compare("calibration version", doc["contract"], context(profile["adapter"]))
    compare("training profile", roster["profile"], profile["sha256"])
    checks = check_reference(
        ticket, doc["global"], doc["joints"], profile, doc["scope"]
    )
    compare("calibration status", doc["checks"], checks)
    rows = checked_json(run / "predictions.json", doc["predictions"])
    need(
        len(rows)
        == doc["actual"]
        == doc["expected"]
        == len({x["token"] for x in rows})
        > 0,
        "Training count differs",
    )
    compare(
        "training inventory",
        sorted(f.stem for f in run.glob("*.npz")),
        sorted(x["token"] for x in rows),
    )
    for row, item in zip(rows, roster["inputs"], strict=True):
        record["current"] = key(row["token"])
        compare(
            "training member",
            item,
            dict(token=row["token"], sha256=row["observable_sha256"]),
        )
        checked_bytes(run / (row["token"] + ".npz"), row["sha256"])
    record.pop("current")
    return doc, rows


def parameters(run, doc, strategy):
    need(
        doc["checks"][strategy] in ("verified", "fixture_only")
        and strategy in doc["parameters"],
        f"{strategy} calibration blocked: verify training evidence and reference differences",
    )
    path = run / (strategy + ".json")
    params = checked_json(path, doc["parameters"][strategy])
    values = doc["global" if strategy == "G" else "joints"]
    compare(
        "sealed parameters",
        params,
        dict(
            strategy=strategy,
            thresholds=[r["threshold"] for r in values],
            alpha=[r["alpha"] for r in values],
            scope=doc["scope"],
            mode="Verify",
            unit=doc["contract"]["profile"]["unit"],
            version=fingerprint(
                [
                    doc["contract"],
                    doc["public_sha256"],
                    doc["predictions"],
                    strategy,
                    values,
                ]
            ),
        ),
    )
    checked_bytes(run / "decisions" / (strategy + ".npz"), doc["decisions"][strategy])
    return path


def process(calibrate_pad, verify_calibration, run_name, strategy):
    if calibrate_pad is not None:
        need(strategy is None, "Strategy selects an already calibrated parameter set")
        return fit(calibrate_pad, run_name)
    need(run_name is None and strategy, "Specify --strategy for reuse")
    run = verify_calibration.absolute()
    need(
        run.parent.name == "calibration" and run.is_dir(),
        "Invalid calibration directory",
    )
    dest = run.parent.parent / "checks"
    dest.mkdir(exist_ok=True)
    with attempt(dest, "atsr-predict") as record:
        doc, _ = unseal(run, record)
        return parameters(run, doc, strategy)
