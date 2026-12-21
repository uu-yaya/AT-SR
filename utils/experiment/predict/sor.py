"""只读匿名组及 PAD 观测轨迹，封存重用索引，不接触评分绑定。"""

import codecs
from dataclasses import fields
import json
from pathlib import Path
import re

import numpy as np

from atsr.pad import PADResult
from utils.io import need, save, sha
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..inputs.sor import PUBLIC, SCHEMA
from ..inputs import sor as preparation
from ..pad_contract import (
    arrays,
    attempt,
    checked_json,
    checked_ref,
    detector,
    key,
)
from .handoff import _serial, only


TRACE_KEYS = {f.name for f in fields(PADResult) if f.name != "parameters"} | {
    "pre_score",
    "score_frames",
    "score_valid",
    "score_reason",
    "reference_vector",
    "token",
    "scheme",
    "joints",
    "restricted_id",
    "persons",
    "source_frames",
    "anchor",
}


def full_alarm(data):
    """只有报警映射到全窗，分数和判定资格仍保留原 16 个中心。"""
    centres = data["frames"]
    need(
        centres.dtype.kind in "iu" and np.array_equal(centres, np.arange(2, 18)),
        "Wrong PAD centres",
    )
    obs = data["observed"]
    need(
        obs.dtype == bool and obs.ndim == 3 and obs.shape[::2] == (20, 17),
        "Invalid PAD observation",
    )
    for k in ("can", "peak", "alarm", "score"):
        need(
            data[k].shape == (16, *obs.shape[1:])
            and (data[k].dtype.kind == "f" if k == "score" else data[k].dtype == bool),
            f"Invalid PAD {k}",
        )
    alarm = np.zeros_like(obs)
    alarm[centres] = data["alarm"]
    need(not (alarm & ~obs).any(), "PAD alarm on unobserved position")
    return alarm


def window(folder, item, threshold):
    """每次消费以同一份已验摘要的字节解包。保留原窗口和临时检测骨架。"""
    token = key(item["token"])
    path = folder / (token + ".npz")
    with only(path):
        data = arrays(path, item["sha256"])
        need(data.keys() == TRACE_KEYS, f"Unexpected PAD fields at {token}")
        compare("scheme", data["scheme"].item(), "B")
        compare("token", data["token"].item(), token)
        alarm = full_alarm(data)
        obs = data["observed"]
        need(
            data["raw"].shape == data["temporary"].shape == (*obs.shape, 2)
            and np.array_equal(data["raw"][obs], data["temporary"][obs]),
            f"Changed observation at {token}",
        )
        need(
            not (data["peak"] & ~data["can"]).any()
            and np.isfinite(data["score"][data["can"]]).all()
            and np.array_equal(
                data["alarm"], data["peak"] & (data["score"] > threshold)
            ),
            f"Incorrect PAD decision at {token}",
        )
        for value in data.values():
            value.setflags(write=False)
    return data, alarm


def public_groups(ticket):
    """逐组核验无真值的成员摘要及组内序号，再允许下游读取窗口。"""
    base = ticket.parent.parent
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.resolve() == ticket
        and ticket.name == key(ticket.stem) + ".json",
        "Expected a public SOR Verify ticket",
    )
    path = base / "prepared.ref"
    with only(path):
        digest = checked_ref(path)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
        need(
            set(reg) == {"public", "private_sha256", "implementation", "detector"},
            "Unexpected public SOR registration",
        )
        key(reg["private_sha256"])
        compare("registered public ticket", ticket.stem, reg["public"])
    compare("preparation", reg["implementation"], sha(preparation.__file__))
    compare("frozen PAD", reg["detector"], detector("B"))
    with only(ticket):
        public = json.loads(ticket.read_bytes())
    need(
        set(public) == {"schema", "mode", "groups"}
        and public["mode"] == "Verify"
        and public["schema"] == PUBLIC
        and fingerprint(public) == ticket.stem,
        "Invalid SOR ticket",
    )
    groups = public["groups"]
    tokens = set()
    need(isinstance(groups, list) and groups, "Empty SOR groups")
    for group in groups:
        members = group["members"]
        need(
            set(group) == {"group", "expected", "members"}
            and isinstance(members, list)
            and members
            and type(group["expected"]) is int
            and group["expected"] == len(members) == groups[0]["expected"]
            and group["group"] == fingerprint(members),
            "Incomplete SOR group",
        )
        for i, m in enumerate(members):
            need(
                set(m) == {"token", "sha256", "position"}
                and type(m["position"]) is int
                and m["position"] == i
                and key(m["token"]) not in tokens,
                "Duplicate or unordered SOR member",
            )
            key(m["sha256"])
            tokens.add(m["token"])
    return groups, digest, reg


def inventory(ticket, groups, threshold, record):
    rows = []
    for g in groups:
        for m in g["members"]:
            record["current"] = m["token"]
            data, alarm = window(ticket.parent, m, threshold)
            rows.append(
                dict(
                    m,
                    group=g["group"],
                    alarms=int(alarm.sum()),
                    filled=int(data["filled"].sum()),
                    reject=int(data["reject"]),
                )
            )
    record.pop("current")
    return rows


def predict(ticket: Path, name: str):
    ticket = ticket.absolute()
    base = ticket.parent.parent
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), "Invalid SOR run name")
    need(
        base.resolve() == base
        and base.parent.name == "Verify"
        and ticket.parent.name == "public"
        and (base / "runs").resolve() == base / "runs"
        and (base / "seals").resolve() == base / "seals",
        "Invalid SOR directory",
    )
    run = base / "runs" / name
    run.mkdir(exist_ok=False, parents=True)
    with attempt(run, "atsr-predict") as record, _serial:
        codecs.lookup("cp437")
        groups, digest, reg = public_groups(ticket)
        record.update(
            schema=SCHEMA,
            implementation=sha(__file__),
            run=name,
            preparation_sha256=digest,
            public=ticket.stem,
            detector=reg["detector"],
            expected=sum(g["expected"] for g in groups),
        )
        rows = inventory(
            ticket, groups, reg["detector"]["parameters"]["threshold"], record
        )
        index = run / "predictions.json"
        save(index, rows)
        seal = run / "predictions_frozen.json"
        save(seal, dict(record, ok=True, actual=len(rows), sha256=sha(index)))
        seals = base / "seals"
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(seal) + "\n")
        return run
