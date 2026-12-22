"""P6 合成计划。份键和有序片段键的笛卡尔积唯一确定一条方案预测。"""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import yaml

from utils.io import need
from utils.readers.volleyball_inventory import EXPECTED
from utils.readers.volleyball_roster import CLASSES
from .inputs.build import fingerprint
from .mpgcn_verify import version
from .pad_contract import ROOT, checked_bytes, checked_json, key

CONFIG = "config/volleyball/recognition-verify.yaml"
CONFIG_SHA = "3e3ab4fbce72272eb4f9a792eb373ff6e4d9351ed86bf4c23575178a356752e6"
SPLIT = "synthetic/test"
CLEAN = "Clean-Ref"
RAW = "Unrepaired"
FULL = "AT-SR"


def config():
    return yaml.safe_load(checked_bytes(ROOT / CONFIG, CONFIG_SHA))


@lru_cache(maxsize=1)
def roster():
    sizes = config()["video_sizes"]
    need((len(sizes), sum(sizes.values())) == EXPECTED["test"], "Synthetic roster size")
    return tuple(
        (SPLIT, video, 100 + 20 * i)
        for video, n in sorted(sizes.items())
        for i in range(n)
    )


@lru_cache(maxsize=1)
def tokens():
    return tuple(fingerprint(member) for member in roster())


def contract():
    return dict(
        schema="atsr.recognition.synthetic.plan-probe.v1",
        mode="Verify",
        formal_eligible=False,
        classes=list(CLASSES),
        model="schedule-probe-v1",
        dtype="float32",
        numpy=np.__version__,
        members_sha256=fingerprint(roster()),
        version=version(
            CONFIG,
            "utils/experiment/recognition_contract.py",
            "utils/experiment/predict/recognition_probe.py",
            "utils/readers/volleyball_roster.py",
        ),
    )


def name(method, c, draw):
    return f"{method}:{c}:{draw}" if draw is not None else f"{method}:{c}"


def comparisons(cfg):
    """顺序与表 59(b)、表 62(a) 一致。"""
    return [(c, a) for c, a in cfg["table59b"] if c in ("C5", "C6")] + [
        (c, "w/o " + module) for module, cs in cfg["table61"].items() for c in cs
    ]


def groups(cfg):
    ref = (CLEAN, "C0")

    def raw(c):
        return (RAW, c) if c != "C0" else ref

    g: dict[str, set[tuple[str, str]]] = {}
    for c in cfg["table59a"]:
        g[f"59a/{c}"] = {ref, raw(c), (FULL, c)}
    for c, a in cfg["table59b"]:
        g[f"59b/{c}/{a}"] = {(a, c), (FULL, c)}
    for module, cs in cfg["table61"].items():
        for c in cs:
            g[f"62/{c}/{module}"] = {("w/o " + module, c), (FULL, c)}
    for c in cfg["table61"]["OFMR"]:
        g[f"18b/{c}"] = g[f"62/{c}/OFMR"] | {ref, raw(c)}
    for table in ("59a", "59b", "62", "18b"):
        g[table] = set().union(*(v for k, v in g.items() if k.startswith(table + "/")))
    g["4.4"] = g["59a"] | g["59b"]
    g["4.5"] = g["62"] | g["18b"]
    g["all"] = g["4.4"] | g["4.5"]
    g["intervals"] = {(m, c) for c, a in comparisons(cfg) for m in (a, FULL)}
    g["C0/Naive-Rep"] = {ref, ("Naive-Rep", "C0")}
    g["C0/AT-SR"] = {ref, (FULL, "C0")}
    for c in ("C1", "C2"):
        g[f"{c}/Mask-Only"] = {raw(c), ("Mask-Only", c)}
    g["C4-C13"] = g["59a/C4"] | g["59a/C13"]
    g["60"] = g["59a"] - {(FULL, "C0")}
    g["17"] = g["59a/C5"]
    g["18a"] = {item for c in cfg["table61"]["OFMR"] for item in g[f"62/{c}/OFMR"]}
    for m, c in g["all"]:
        g[f"{m}:{c}"] = {(m, c)}
    g["Unrepaired:C0"] = {ref}
    return g


def expand(request):
    cfg = config()
    catalog = groups(cfg)
    need(isinstance(request, list) and request, "Empty request")
    wanted: set[tuple[str, str]] = set()
    for q in request:
        need(q in catalog, f"Unknown comparison {q}")
        wanted.update(catalog[q])
    rows = {}
    for method, c in sorted(wanted, key=lambda x: (int(x[1][1:]), x[0])):
        for draw in [None] if c == "C0" else cfg["draws"]:
            # 探针无随机扰动。非 C0 按轮次绑定唯一的合成输入版本。
            item = dict(
                method=method,
                condition=c,
                draw=draw,
                split=SPLIT,
                input_id=fingerprint([CONFIG_SHA, c, draw]),
                n=len(roster()),
            )
            if draw is None:
                item["seed"] = None
            rows[name(method, c, draw)] = item
    return rows


def index(previous, previous_sha256):
    if previous is None:
        need(previous_sha256 is None, "Unexpected index digest")
        return {}
    doc = checked_json(previous.absolute(), key(previous_sha256))
    allowed = expand(["all"])
    need(
        set(doc) == {"contract", "entries"}
        and fingerprint(doc["contract"]) == fingerprint(contract())
        and isinstance(doc["entries"], dict)
        and set(doc["entries"]) <= set(allowed),
        "Foreign index, version or group",
    )
    return doc["entries"]


def load_piece(identity, entry):
    """先核整份，再验各身份、次序和原始分量。调用方只读取所请求的份。"""
    need(
        isinstance(entry, dict) and set(entry) == {"path", "sha256", "members_sha256"},
        "Bad reference",
    )
    path = Path(entry["path"])
    doc = json.loads(checked_bytes(path, entry["sha256"]))
    need(
        set(doc) == {"identity", "rows", "contract_id"}
        and doc["contract_id"] == fingerprint(contract())
        and fingerprint(doc["identity"]) == fingerprint(identity),
        "Foreign method, condition, draw or model",
    )
    rows = doc["rows"]
    need(isinstance(rows, list) and len(rows) == len(tokens()), "Member count mismatch")
    offset = int(fingerprint(identity)[:8], 16)
    for i, (row, token) in enumerate(zip(rows, tokens(), strict=True)):
        need(
            isinstance(row, dict)
            and set(row) == {"token", "scores", "prediction"}
            and row["token"] == token
            and type(row["prediction"]) is int
            and isinstance(row["scores"], list)
            and len(row["scores"]) == len(CLASSES)
            and all(type(x) is float for x in row["scores"]),
            f"Invalid member at {i}: {roster()[i]}",
        )
        # 交接探针的标量判据。逐项核对所有分量，不调用前向或读取标签。
        base = int(token[:8], 16) + offset
        for j, value in enumerate(row["scores"]):
            reference = float((base * (j + 3) + j * j) % 251)
            need(
                value.hex() == reference.hex(),
                f"Probe mismatch at {roster()[i]}, component {j}",
            )
    values = np.asarray([row["scores"] for row in rows])
    ok = np.isfinite(values).all(axis=1) & (
        values.argmax(1) == [r["prediction"] for r in rows]
    )
    if not ok.all():
        raise ValueError(f"Invalid prediction at {roster()[int(np.argmin(ok))]}")
    need(
        entry["members_sha256"] == fingerprint([identity, tokens()]),
        "Member key digest",
    )
    return rows
