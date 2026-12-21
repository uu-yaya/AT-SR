"""完整 PAD 的工程验收。公共票据和私有绑定独立，禁止跨模式复用。"""

from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import re
import sys
from uuid import uuid4

import numpy as np

from atsr.pad import get_parameters
from utils.io import need, now, save, sha
from .inputs.build import fingerprint
from .inputs.manifests import content


PUBLIC = "atsr.pad.public.v1"
SCHEMA = "atsr.pad.verify.v1"
VISIBLE = {"xy", "observed", "occupied", "persons", "frames", "anchor"}
ROOT = Path(__file__).resolve().parents[2]


METHODS = {"A": "PAD w/o MCTI", "B": "PAD"}


def detector(scheme="B"):
    """只使用冻结的全局阈值。以配置中的完整值和源码标识预测版本。"""
    need(scheme in METHODS, "Unknown PAD scheme")
    pars = asdict(get_parameters("PAD-G"))
    pars["centres"] = list(pars["centres"])
    paths = (
        "atsr/pad/temporal_offset_detector.py",
        "atsr/pad/missing_state_parser.py",
        "atsr/pad/gap_endpoint_indexer.py",
        "atsr/resources/volleyball/parameters.json",
        (
            "utils/experiment/predict/pad_trace.py"
            if scheme == "B"
            else "utils/experiment/predict/pad_baseline.py"
        ),
        "utils/experiment/predict/handoff.py",
        "utils/experiment/predict/pad.py",
        "utils/experiment/pad_contract.py",
        "utils/experiment/pad_cli.py",
        "uv.lock",
    )
    return dict(
        scheme=scheme,
        method=METHODS[scheme],
        parameters=pars,
        implementation={p: sha(ROOT / p) for p in paths},
    )


def key(value):
    need(
        isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value),
        "Invalid content key",
    )
    return value


def arrays_id(arrays):
    return fingerprint(
        {k: v.item() if k == "anchor" else content(v) for k, v in arrays.items()}
    )


def checked_ref(path):
    """封存登记的自身位置也要验证，不能先跟随链接读取。"""
    need(
        path.resolve() == path and path.is_file(),
        f"Unexpected registration location: {path}"
        if path.exists()
        else f"No such file: {path}",
    )
    return key(path.read_text().strip())


def checked_bytes(path, digest):
    need(path.resolve() == path, f"Unexpected file location {path}")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == key(digest), f"File digest mismatch: {path}")
    return raw


def checked_json(path, digest):
    return json.loads(checked_bytes(path, digest))


def arrays(path, digest):
    """摘要及解包共用同一字节快照。"""
    raw = checked_bytes(path, digest)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        need(len(data.files) == len(set(data.files)), f"Duplicate array {path}")
        return dict(data)


def environment():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
    )


@contextmanager
def attempt(directory, entry):
    """失败只增加诊断回执，不能覆盖正常封存。"""
    record = dict(
        schema=SCHEMA,
        mode="Verify",
        entry=entry,
        command=sys.argv,
        environment=environment(),
        time=now(),
    )
    try:
        yield record
    except Exception as exc:
        path = directory / ("failure-" + uuid4().hex + ".json")
        save(path, dict(record, ok=False, error=f"{type(exc).__name__}: {exc}"))
        print(path)
        raise


def public_ticket(path, *, schema=PUBLIC, raw=None):
    need(
        path.parent.name == "public"
        and path.resolve() == path
        and path.name == key(path.stem) + ".json",
        "Expected a public PAD ticket",
    )
    if raw is None:
        raw = path.read_bytes()
    data = json.loads(raw)
    need(
        set(data) == {"schema", "mode", "inputs"}
        and data["schema"] == schema
        and data["mode"] == "Verify"
        and path.stem == fingerprint(data),
        "Invalid public ticket",
    )
    rows = data["inputs"]
    need(
        rows and len({key(r["token"]) for r in rows}) == len(rows),
        "Empty or duplicate ticket",
    )
    for row in rows:
        need(set(row) == {"token", "sha256"}, "Unexpected public metadata")
        key(row["sha256"])
    return rows, sha256(raw).hexdigest()
