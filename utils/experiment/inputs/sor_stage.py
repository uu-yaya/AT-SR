"""准备端按已核验的用途登记分支权限。预测端只核对摘要。"""

import fcntl
from pathlib import Path
from utils.io import need
from . import acceptance, dependencies, sor as prep
from .build import fingerprint
from ..pad_contract import attempt, checked_ref, checked_json

PURPOSE = {"offsets": "2.1", "blce": "2.2A"}


def bindings(root, rows):
    """登记成员的内容身份已由上游逐件确认。连同共同池筛选逐份比对登记原件。"""
    sparse = acceptance.records(root, rows)
    dependencies.confirm(root, dict(sparse=sparse))


def check_source(source):
    # 只投影本次实际请求的条件、轮次。原 PAD 封存可以覆盖其他轮次。
    ref = source["batch"]
    path = Path(ref["path"])
    root = path.parents[2]
    wanted = {(g["condition"], g["draw"]) for g in source["groups"]}
    with (root / "Verify/recovery.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        body = checked_json(path, ref["sha256"])
        rows = [r for r in body["inputs"] if (r["condition"], r["draw"]) in wanted]
        need(
            len(rows) == len(wanted) * len(body["originals"]),
            "Incomplete P3 binding projection",
        )
        bindings(root, rows)


def prepare(experiment):
    ticket = prep.prepare(experiment)
    if ticket.name == "plan.json":
        return ticket
    base = ticket.parents[1]
    digest = checked_ref(base / "prepared.ref")
    reg = checked_json(base / "prepared.json", digest)
    prepared = checked_json(base / "private.json", reg["private_sha256"])
    cfg = prepared["config"]
    for stage, purpose in PURPOSE.items():
        if cfg["purpose"] == purpose:
            with attempt(base, "atsr-inputs") as rec:
                rec.update(config=cfg, stage=stage, schema=prep.SCHEMA)
                check_source(prepared["source"])
            with (base / "stage.ref").open("x") as f:
                f.write(fingerprint([stage, digest]) + "\n")
    return ticket
