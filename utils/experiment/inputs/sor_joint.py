"""将补充 PAD 和 P2 封存按同版 P0 批次合组。复评分重复查验全部来源。"""

import codecs
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
import yaml

from utils.io import need, sha
from ..pad_contract import (
    attempt,
    checked_bytes,
    checked_json,
    checked_ref,
    key,
    public_ticket,
)
from ..predict import sor_extra as producer
from ..predict.handoff import _serial
from ..predict.sor import window
from ..scoring.pad import verify_inputs
from . import sor, sor_extra as extra, sor_stage
from .acceptance import compare


def sealed(run):
    base = run.parents[1]
    need(
        run.parent.name == "runs"
        and base.parent.name == "Verify"
        and run.resolve() == run,
        "Invalid supplemental run",
    )
    anchor = checked_ref(base / "seals" / (run.name + ".ref"))
    seal = checked_json(run / "predictions_frozen.json", anchor)
    need(
        seal["entry"] == "atsr-predict"
        and seal["ok"] is True
        and seal["schema"] == extra.SCHEMA
        and seal["mode"] == "Verify"
        and seal["run"] == run.name,
        "Invalid supplemental seal",
    )
    compare("version", seal["implementation"], sha(producer.__file__))
    ticket = base / "public" / (key(seal["public"]) + ".json")
    predictions = checked_json(run / "predictions.json", seal["sha256"])
    with _serial:
        codecs.lookup("cp437")
        digest, reg = producer.registration(ticket)
        compare("registration", seal["preparation_sha256"], digest)
        compare("schema", reg["schema"], extra.RAW)
        compare("detector", seal["detector"], reg["detector"])
        items, ticket_sha = public_ticket(ticket, schema=extra.RAW)
        compare("ticket", ticket_sha, seal["public_sha256"])
        compare(
            "inventory",
            sorted(p.name for p in run.glob("*.npz")),
            sorted(i["token"] + ".npz" for i in items),
        )
        need(
            len(items) == seal["expected"] == seal["actual"],
            "Incomplete supplemental input count",
        )
        for item, pred in zip(items, predictions, strict=True):
            compare("token", item["token"], pred["token"])
            compare("observable", item["sha256"], pred["observable_sha256"])
            window(run, pred, reg["detector"]["parameters"]["threshold"])
    private = checked_json(base / "private.json", reg["private_sha256"])
    need(
        private["ok"] is True
        and private["entry"] == "atsr-inputs"
        and private["mode"] == "Verify"
        and private["schema"] == extra.SCHEMA
        and private["actual"] == private["expected"] == len(items),
        "Invalid supplemental preparation",
    )
    for k in ("implementation", "public"):
        compare(k, reg[k], private[k])
    return anchor, private, items, predictions, seal


def source(spec):
    work = dict(spec)
    run = Path(work.pop("c7_run"))
    other = [c for c in work["conditions"] if c != "C7"]
    need(
        work["purpose"] == "2.2A"
        and work["split"] == "test"
        and work["scope"] == "synthetic-Verify"
        and "C7" in work["conditions"]
        and bool(other) == ("pad_run" in work),
        "Invalid C7 request",
    )
    anchor, private, items, preds, record = sealed(run)
    with extra.accepted(private["config"]) as (root, rows, orig, ref, matrix, weights):
        compare("P0 batch", ref, private["batch"])
        wanted = sor.selection(dict(work, pad_run=work.get("pad_run")), matrix)
        verify_inputs(run, private, items, preds, root, rows, orig, record)
        groups, names = sor.groups(
            rows, preds, [x for x in wanted if x[0] == "C7"], len(orig)
        )
    info = dict(c7_seal=anchor, batch=ref, matrix=matrix["sha256"], weights=weights)
    if other:
        prev, src = sor.source(dict(work, conditions=other))
        for k in ("batch", "matrix", "weights"):
            compare("joint " + k, info[k], src[k])
        info["pad_seal"] = src["pad_seal"]
        names.extend(src["groups"])
        groups.extend(prev)
    order = {pair: i for i, pair in enumerate(wanted)}
    names.sort(key=lambda g: order[g["condition"], g["draw"]])
    compare("groups", [(g["condition"], g["draw"]) for g in names], wanted)
    return sorted(groups, key=lambda g: g["group"]), dict(info, groups=names)


def prepare(experiment):
    cfg = experiment.resolve()
    raw = cfg.read_bytes()
    try:
        spec = yaml.safe_load(raw)
    except yaml.YAMLError:
        # 交由原准备入口保留配置解析失败的回执。
        spec = None
    if not isinstance(spec, dict) or "c7_run" not in spec:
        from .sor_stage import prepare as original

        return original(experiment)
    base = cfg.parent / "workdir/sor/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        for k in ("c7_run", "pad_run"):
            if k in spec:
                spec[k] = str((cfg.parent / spec[k]).absolute())
        rec.update(
            schema=sor.SCHEMA,
            config=spec,
            config_sha256=sha256(raw).hexdigest(),
            implementation=extra.implementation(True),
        )
        groups, ref = source(spec)
        rec["source"] = ref
        sor_stage.check_source(ref)
        source_paths = {
            g["group"]: Path(spec["c7_run" if g["condition"] == "C7" else "pad_run"])
            for g in ref["groups"]
        }
        for group in groups:
            for item in group["members"]:
                file = item["token"] + ".npz"
                with (folder / file).open("xb") as f:
                    f.write(
                        checked_bytes(
                            source_paths[group["group"]] / file, item["sha256"]
                        )
                    )
        return extra.publish(
            base, rec, dict(schema=producer.PUBLIC, mode="Verify", groups=groups)
        )


def bind(private, groups, reg):
    prepared = checked_json(private, reg["private_sha256"])
    need(
        prepared["entry"] == "atsr-inputs"
        and prepared["schema"] == sor.SCHEMA
        and prepared["mode"] == "Verify"
        and prepared["ok"] is True,
        "Invalid joint preparation",
    )
    for k in ("implementation", "public"):
        compare(k, reg[k], prepared[k])
    expected, ref = source(prepared["config"])
    compare("P3 source binding", prepared["source"], ref)
    compare("P3 group order", groups, expected)
    return prepared
