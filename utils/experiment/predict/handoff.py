"""合成 Verify 的交接探针。不给预测函数配置、标签、生成记录或评价路径。"""

import codecs
from contextlib import contextmanager
from threading import Lock
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from atsr.observations import observed_coordinates
from utils.io import need, save, sha
from ..inputs.build import fingerprint
from ..inputs.manifests import content

_allowed: Path | None = None
_serial = Lock()
FIELDS = {"xy", "observed", "occupied", "frames", "persons", "anchor", "ball"}


def check_read(event, args):
    path = _allowed
    if path is None or event not in ("open", "os.listdir", "os.scandir"):
        return
    if (
        event != "open"
        or not isinstance(args[0], (str, bytes, os.PathLike))
        or Path(os.fsdecode(args[0])).absolute() != path
        or path.is_symlink()
        or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    ):
        raise PermissionError(
            f"Verify prediction read outside observable input: {args[0]}"
        )


sys.addaudithook(check_read)


@contextmanager
def only(path):
    global _allowed
    _allowed = path
    try:
        yield
    finally:
        _allowed = None


def probe(arrays):
    """只用当前有效位置构造二值探针，检查交接流程，不评估分类性能。"""
    valid = arrays["observed"]
    xy = observed_coordinates(arrays["xy"], valid)
    need(np.isfinite(xy).all() and not xy[~valid].any(), "Invalid observed coordinates")
    return int(valid.any())


def predict_one(folder, item):
    token = item["token"]
    need(
        set(item) == {"token", "sha256"} and re.fullmatch("[0-9a-f]{64}", token),
        "Invalid public entry",
    )
    path = folder / (token + ".npz")
    with only(path):
        raw = path.read_bytes()
        need(
            hashlib.sha256(raw).hexdigest() == item["sha256"],
            "Public input digest mismatch",
        )
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            fields = set(data.files)
            need(
                len(fields) == len(data.files)
                and fields in (FIELDS, FIELDS | {"joint_types"}),
                "Unexpected observable fields",
            )
            arrays = dict(data)
            need(
                arrays["anchor"].shape == () and arrays["anchor"].dtype.kind in "iu",
                "Invalid anchor",
            )
            visible = fingerprint(
                {
                    k: v.item() if k == "anchor" else content(v)
                    for k, v in arrays.items()
                }
            )
            prediction = probe(arrays)
    return dict(
        token=token,
        observable_sha256=item["sha256"],
        observable_id=visible,
        prediction=prediction,
    )


def run(ticket, run_name):
    # Verify 单独进程内串行处理。工作线程同样受审计，离开作用域即撤销限制。
    with _serial:
        return predict_batch(ticket, run_name)


def predict_batch(ticket, run_name):
    need(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", run_name), "Invalid run name")
    ticket = ticket.absolute()
    need(
        ticket.parent.name == "public"
        and ticket.parent.resolve() == ticket.parent
        and re.fullmatch("[a-f0-9]{64}\\.json", ticket.name),
        "Expected a public Verify ticket",
    )
    codecs.lookup("cp437")
    with only(ticket):
        raw = ticket.read_bytes()
        batch = json.loads(raw)
        need(
            ticket.stem == fingerprint(batch)
            and set(batch) == {"schema", "inputs"}
            and batch["schema"] == "atsr.verify.public.v1",
            "Invalid Verify ticket",
        )
    items = batch["inputs"]
    need(
        items and len({i["token"] for i in items}) == len(items),
        "Missing or duplicate observable input",
    )
    rows = [predict_one(ticket.parent, i) for i in items]
    out = ticket.parent.parent / "runs" / run_name
    out.mkdir(parents=True, exist_ok=False)
    predictions = out / "predictions.json"
    save(predictions, rows)
    save(
        out / "predictions_frozen.json",
        dict(
            scope="synthetic-Verify",
            method="observation-probe",
            public_sha256=hashlib.sha256(raw).hexdigest(),
            sha256=sha(predictions),
            count=len(rows),
        ),
    )
    return out
