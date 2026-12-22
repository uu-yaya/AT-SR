"""合成比较的调用凭据。输出相等不能证明执行了两次。"""

from datetime import datetime, timedelta
from pathlib import Path
import platform
import sys
from uuid import UUID

import numpy as np
import torch

from utils.io import need
from .inputs.build import fingerprint as fp
from .pad_contract import key


def environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )


def stamp(doc, out):
    # dispatch 已为本次调用独占创建 UUID 目录。公开封存只保存命令与环境的摘要。
    identity = dict(
        id=out.name, command=fp(sys.argv[1:]), environment=fp(environment())
    )
    return dict(identity, binding=fp([identity, doc]))


def check(doc):
    base = doc.copy()
    item = base.pop("execution", None)
    need(
        type(item) is dict and set(item) == {"id", "command", "environment", "binding"},
        "Missing or invalid execution identity",
    )
    identifier = item["id"]
    need(
        type(identifier) is str and UUID(identifier, version=4).hex == identifier,
        "Invalid execution ID",
    )
    key(item["command"])
    key(item["environment"])
    identity = {k: v for k, v in item.items() if k != "binding"}
    need(item["binding"] == fp([identity, base]), "Different execution binding")
    return base


def receipt(doc, target, digest, grant):
    ticket = doc["ticket"]
    return dict(
        execution_id=doc["execution"]["id"],
        model_sha256=fp([doc["before"], doc["after"]]),
        batches_sha256=fp(doc["batches"]),
        seal=str(target),
        seal_sha256=digest,
        grant_sha256=grant,
        pieces=len(ticket["jobs"]),
        members=len(ticket["jobs"]) * len(ticket["members"]),
        computed=len(doc["computed"]),
        reused=len(doc["reused"]),
        calls=len(doc["batches"]),
        padding=sum(b["padding"] for b in doc["batches"]),
        formal_eligible=False,
    )


def check_receipt(doc, run, grant):
    """只核对已按外部凭据验封的冷启动。命令中的路径不作为读件授权。"""
    check(doc)
    item = doc["execution"]
    need(
        not doc["reused"] and doc["previous"] is None and doc["batches"],
        "Expected cold replay without reuse",
    )
    need(
        type(run) is dict
        and set(run) >= {"seal", "seal_sha256", "command", "environment", "time"},
        "Incomplete replay receipt",
    )
    target = Path(run["seal"])
    need(
        target.name == "seal.json" and target.parent.name == item["id"],
        "Replay execution path",
    )
    cmd = run["command"]
    need(type(cmd) is list and fp(cmd) == item["command"], "Different replay command")
    options: dict[str, str] = {}
    tokens = iter(cmd)
    for arg in tokens:
        flag, sep, value = arg.partition("=")
        if not sep:
            value = next(tokens, "")
        need(value and flag not in options, "Malformed replay command")
        options[flag] = value
    need(
        set(options) == {"--predict-comparison", "--grant-sha256", "--output-root"}
        and options["--grant-sha256"] == grant
        and Path(options["--predict-comparison"]).name == "grant.json",
        "Expected a cold comparison command",
    )
    need(fp(run["environment"]) == item["environment"], "Different replay environment")
    t = run["time"]
    need(isinstance(t, str), "Missing replay time")
    when = datetime.fromisoformat(t)
    need(
        when.utcoffset() == timedelta(hours=8)
        and when.isoformat(timespec="seconds") == t,
        "Invalid replay time",
    )
    expected = dict(
        schema="atsr.mpgcn.verify.v1",
        entry="--predict-comparison",
        mode="Verify",
        formal=False,
        scope="synthetic",
        command=cmd,
        time=t,
        environment=run["environment"],
        ok=True,
        **receipt(doc, target, key(run["seal_sha256"]), grant),
    )
    need(fp(run) == fp(expected), "Replay metadata or counts differ")
