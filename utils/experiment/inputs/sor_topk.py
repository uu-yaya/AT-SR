"""先验封 2.3 B，重建来源和数值序，再授权 2.3 C 取用整组。"""

import codecs
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import yaml
from utils.io import need, save, sha
from utils.readers.registry import audit_factory
from .. import sor_topk as contract
from ..pad_contract import ROOT, attempt, checked_json
from ..predict.handoff import _serial
from ..predict import sor_extra
from ..scoring import sor as audit
from . import sor, sor_stage, sor_writeback, batch
from .acceptance import compare
from .build import fingerprint


def reconstruct(spec, upstream, proof):
    groups, reg, _, runs = upstream
    run, index = runs["O-FB"]
    path = run.parents[1] / "private.json"
    b = (
        sor_writeback.bind(
            path, groups, reg, producer_sha256=proof["writeback_input_sha256"]
        )
        if reg.get("schema") == sor_extra.PUBLIC
        else audit.bind(path, groups, reg)
    )
    src = b["source"]
    sor_stage.check_source(src)
    compare("B purpose", b["config"]["purpose"], "2.3B")
    for k in ("split", "scope"):
        compare("B " + k, b["config"][k], spec[k])
    body = checked_json(Path(src["batch"]["path"]), src["batch"]["sha256"])
    matrix = batch.matrix_config(
        ROOT, audit_factory(body["source_versions"]["reader"]["adapter"])
    )
    compare("B matrix", src["matrix"], matrix["sha256"])
    request = dict(spec)
    compare("B run", request.pop("writeback_run"), str(run))
    wanted = sor.selection(dict(request, pad_run=str(run)), matrix)
    labels = {(g["condition"], g["draw"]): g for g in src["groups"]}
    need(all(k in labels for k in wanted), "Missing B group coverage")
    names = [labels[k] for k in wanted]
    ids = [g["group"] for g in names]
    chosen = contract.project(
        groups, index, [g["group"] for g in groups if g["group"] in ids]
    )
    need(len(chosen) == len(names), "Incomplete B groups")
    return chosen, dict(src, groups=names)


def validate(spec):
    required = {
        "schema",
        "mode",
        "scope",
        "split",
        "conditions",
        "purpose",
        "writeback_run",
    }
    need(
        set(spec) in (required, required | {"draws"})
        and spec["schema"] == sor.SCHEMA
        and spec["mode"] == "Verify"
        and spec["purpose"] == "2.3C"
        and spec["scope"] == "synthetic-Verify"
        and spec["split"] == "test",
        "Expected synthetic Verify 2.3C writeback_run",
    )


def prepare(experiment):
    cfg = experiment.resolve()
    raw = cfg.read_bytes()
    try:
        spec = yaml.safe_load(raw)
    except yaml.YAMLError:
        spec = None
    # 早期 2.3C 的 pad_run 只核对 PAD 交接。只有 writeback_run 才能选前 K。
    if (
        not isinstance(spec, dict)
        or spec.get("purpose") != "2.3C"
        or "writeback_run" not in spec
    ):
        return sor_writeback.prepare(experiment)
    base = cfg.parent / "workdir/sor/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        rec.update(
            schema=contract.SCHEMA, config=spec, config_sha256=sha256(raw).hexdigest()
        )
        validate(spec)
        run = (cfg.parent / spec["writeback_run"]).absolute()
        spec["writeback_run"] = str(run)
        with _serial:
            codecs.lookup("cp437")
            upstream = contract.parent(run, rec)
        groups, src = reconstruct(spec, upstream, rec["writeback"])
        ticket = contract.ticket_data(groups, rec["writeback"])
        public = fingerprint(ticket)
        path = folder / (public + ".json")
        save(path, ticket)
        rec.update(source=src, public=public, implementation=contract.version())
        private = base / "private.json"
        save(private, dict(rec, ok=True))
        reg = base / "prepared.json"
        save(
            reg,
            dict(
                schema=contract.SCHEMA,
                mode="Verify",
                public=public,
                private_sha256=sha(private),
                writeback_run=str(run),
                implementation=rec["implementation"],
                groups=[g["group"] for g in groups],
            ),
        )
        with (base / "prepared.ref").open("x") as f:
            f.write(sha(reg) + "\n")
        return path


def bind(private, reg, upstream, groups, proof):
    data = checked_json(private, reg["private_sha256"])
    need(
        data["entry"] == "atsr-inputs" and data["ok"] is True,
        "Invalid topk preparation",
    )
    for k in ("schema", "mode", "implementation", "public"):
        compare(k, data[k], reg[k])
    compare("sealed B", data["writeback"], proof)
    validate(data["config"])
    expected, source = reconstruct(data["config"], upstream, proof)
    compare("topk members", expected, groups)
    compare("topk source", data["source"], source)
    return data
