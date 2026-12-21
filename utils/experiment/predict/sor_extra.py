"""P3 补充输入的受限 PAD-G 封存与匿名组读取。"""

import codecs
import json
import re
from pathlib import Path
from utils.io import need, save, sha
from ..inputs import sor_extra as prep
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import (
    attempt,
    checked_json,
    checked_ref,
    detector,
    key,
    public_ticket,
)
from . import sor, pad
from .handoff import _serial, only

PUBLIC = "atsr.sor.groups.v1"


def registration(ticket):
    base = ticket.parents[1]
    need(
        ticket.parent.name == "public"
        and base.parent.name == "Verify"
        and ticket.resolve() == ticket
        and ticket.name == key(ticket.stem) + ".json",
        "Invalid public ticket",
    )
    path = base / "prepared.ref"
    with only(path):
        digest = checked_ref(path)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
    if "schema" in reg:
        need(
            set(reg)
            == {"public", "private_sha256", "implementation", "detector", "schema"}
            and reg["schema"] in (PUBLIC, prep.RAW),
            "Invalid registration",
        )
        key(reg["private_sha256"])
        compare("public", ticket.stem, reg["public"])
        compare(
            "preparation",
            prep.implementation(reg["schema"] == PUBLIC),
            reg["implementation"],
        )
        compare("PAD", detector(), reg["detector"])
    return digest, reg


def groups(ticket):
    digest, reg = registration(ticket)
    if "schema" not in reg:
        return sor.public_groups(ticket)
    compare("groups", PUBLIC, reg["schema"])
    with only(ticket):
        obj = json.loads(ticket.read_bytes())
    need(
        set(obj) == {"schema", "mode", "groups"}
        and obj["schema"] == PUBLIC
        and obj["mode"] == "Verify"
        and fingerprint(obj) == ticket.stem,
        "Invalid group ticket",
    )
    items = obj["groups"]
    tokens: set[str] = set()
    need(isinstance(items, list) and items, "Missing groups")
    for g in items:
        members = g["members"]
        need(
            set(g) == {"group", "members", "expected"}
            and isinstance(members, list)
            and members
            and type(g["expected"]) is int
            and len(members) == g["expected"] == items[0]["expected"]
            and fingerprint(members) == g["group"],
            "Invalid group",
        )
        for i, m in enumerate(members):
            need(
                set(m) == {"position", "token", "sha256"}
                and type(m["position"]) is int
                and m["position"] == i
                and key(m["token"]) not in tokens,
                "Invalid member",
            )
            tokens.add(m["token"])
            key(m["sha256"])
    return items, digest, reg


def predict(ticket: Path, name: str):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
        and base.parent.name == "Verify"
        and all((base / d).resolve() == base / d for d in ("runs", "seals")),
        "Invalid supplemental PAD run",
    )
    run = base / "runs" / name
    run.mkdir(parents=True, exist_ok=False)
    with attempt(run, "atsr-predict") as rec, _serial:
        codecs.lookup("cp437")
        binding, reg = registration(ticket)
        need(reg.get("schema") == prep.RAW, "Expected supplemental ticket")
        with only(ticket):
            inputs, digest = public_ticket(ticket, schema=prep.RAW)
        rec.update(
            schema=prep.SCHEMA,
            preparation_sha256=binding,
            detector=reg["detector"],
            public=ticket.stem,
            public_sha256=digest,
            implementation=sha(__file__),
            run=name,
            expected=len(inputs),
        )
        rows = []
        for item in inputs:
            rec["current"] = item["token"]
            rows.append(pad.one(ticket.parent, item, run, "B"))
        rec.pop("current")
        save(run / "predictions.json", rows)
        seal = run / "predictions_frozen.json"
        save(
            seal,
            dict(rec, ok=True, actual=len(rows), sha256=sha(run / "predictions.json")),
        )
        (base / "seals").mkdir(exist_ok=True)
        with (base / "seals" / (name + ".ref")).open("x") as f:
            f.write(sha(seal) + "\n")
        return run
