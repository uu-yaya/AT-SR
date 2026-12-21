"""仅从公开票据读取输入。每次运行独立封存，不调用修复或识别。"""

import codecs
import json
from pathlib import Path
import re

import numpy as np

from utils.io import need, save, sha
from ..inputs.pad_scope import BASELINE
from ..pad_contract import (
    PUBLIC,
    VISIBLE,
    arrays,
    arrays_id,
    attempt,
    detector,
    checked_json,
    key,
    public_ticket,
)
from .handoff import _serial, only
from .pad_trace import trace, ScoreReason
from .pad_baseline import baseline, BaselineReason


def one(folder, item, out, scheme):
    token = item["token"]
    filename = token + ".npz"
    path = folder / filename
    with only(path):
        values = arrays(path, item["sha256"])
        need(values.keys() == VISIBLE, "Unexpected input channels")
        measured = arrays_id(values)
        for value in values.values():
            value.setflags(write=False)
        evaluate = baseline if scheme == "A" else trace
        data = evaluate(
            values["xy"], observed=values["observed"], occupied=values["occupied"]
        )
        need(measured == arrays_id(values), "Detector mutated its input")
    data.update(
        token=np.asarray(token),
        scheme=np.asarray(scheme),
        joints=np.arange(data["observed"].shape[-1]),
        restricted_id=np.asarray(measured),
        persons=values["persons"],
        source_frames=values["frames"],
        anchor=values["anchor"],
    )
    np.savez_compressed(out / filename, **data)
    return dict(
        token=token,
        restricted_id=measured,
        observable_sha256=item["sha256"],
        sha256=sha(out / filename),
        reject=int(data["reject"]),
    )


def baseline_registration(base, ticket):
    # 这里只核对准备端的纯摘要。用途、成员和评价数据仍归评分端。
    ref = base / "baseline.ref"
    with only(ref):
        digest = key(ref.read_text().strip())
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
        need(
            isinstance(reg, dict)
            and set(reg)
            in (
                {"public", "private_sha256"},
                {"public", "private_sha256", "permission"},
            )
            and reg["public"] == ticket.stem,
            "Wrong baseline registration",
        )
        key(reg["private_sha256"])
        if "permission" in reg:
            key(reg["permission"])
    return digest


def predict(ticket: Path, name: str, scheme="B"):
    ticket = ticket.absolute()
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), "Invalid PAD run name")
    base = ticket.parent.parent
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and base.resolve() == base,
        "Expected a public PAD Verify ticket",
    )
    run = base / "runs" / name
    run.mkdir(parents=True, exist_ok=False)
    with attempt(run, "atsr-predict") as record, _serial:
        codecs.lookup("cp437")
        record.update(
            detector=detector(scheme),
            run=name,
            score_reasons={
                v.name: v.value
                for v in (BaselineReason if scheme == "A" else ScoreReason)
            },
        )
        with only(ticket):
            raw = ticket.read_bytes()
            schema = json.loads(raw)["schema"]
            need(schema in (PUBLIC, BASELINE), "Invalid public ticket")
            need(schema != BASELINE or scheme == "B", "P2 requires complete PAD")
            inputs, digest = public_ticket(ticket, schema=schema, raw=raw)
        if schema == BASELINE or (base / "baseline.ref").exists():
            need(schema == BASELINE, "Wrong baseline registration")
            record["preparation_sha256"] = baseline_registration(base, ticket)
        record.update(input_schema=schema)
        record.update(expected=len(inputs), public_sha256=digest)
        rows = []
        for item in inputs:
            record["current"] = item["token"]
            rows.append(one(ticket.parent, item, run, scheme))
        record.pop("current")
        index = run / "predictions.json"
        save(index, rows)
        seal = run / "predictions_frozen.json"
        save(seal, dict(record, ok=True, actual=len(rows), sha256=sha(index)))
        seals = base / "seals"
        seals.mkdir(exist_ok=True)
        # 独立登记封存摘要，改写运行目录不能重签旧结果。
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(seal) + "\n")
        return run
