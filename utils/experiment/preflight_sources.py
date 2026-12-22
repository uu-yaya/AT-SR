"""F02。仅在内存核验合成来源。准备方保管来源总表，角色只收到独立投影。"""

from copy import deepcopy
from math import isfinite
from types import MappingProxyType

from .preflight import digest
from . import preflight_source_volleyball as volleyball

_ADAPTERS = MappingProxyType({volleyball.NAME: volleyball})
_MODE = "synthetic-Verify"
_BLIND = {"validate", "predict"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _header(adapter):
    return dict(adapter=adapter.NAME, mode=_MODE, formal_eligible=False)


def _validate(document, fields):
    _require(type(document) is dict, "Expected synthetic document")
    name = document.get("adapter")
    _require(type(name) is str and name in _ADAPTERS, "Unregistered source adapter")
    adapter = _ADAPTERS[name]
    header = _header(adapter)
    _require(
        set(document) == set(header) | set(fields),
        "Unexpected or missing source fields",
    )
    _require(
        document["mode"] == _MODE and document["formal_eligible"] is False,
        "Restricted to synthetic-Verify, no Formal eligibility",
    )
    return adapter


def synthetic_sources():
    """合成名册和源数据。标签单独保管，预测只读另行生成的观测态。"""
    return dict(
        **_header(volleyball),
        raw={s: list(volleyball.rows(s)) for s in volleyball.VIDEOS},
        observed=list(volleyball.rows("test", observed_only=True)),
    )


def synthetic_private(split):
    """供受控侧提供的独立合成标签替身。"""
    _require(split in volleyball.VIDEOS, "Unexpected supervision split")
    return list(volleyball.private_rows(split))


def verify_sources(sources):
    """准备侧复核全量成员。核对顺序、视频互斥、每个张量与单独的观测态。"""
    adapter = _validate(sources, ("raw", "observed"))
    return dict(**_header(adapter), **adapter.verify_inventory(sources))


def _scope(adapter, role, split):
    _require(type(role) is str and role in adapter.POLICY, "Unsupported role")
    splits, fields = adapter.POLICY[role]
    _require(type(split) is str and split in splits, f"{role}: forbidden split")
    return {"predict": "observed", "calibrate": "pose"}.get(role, "raw"), fields


def _ticket(adapter, role, split):
    kind, fields = _scope(adapter, role, split)
    binding = digest(
        [adapter.NAME, _MODE, role, split, sorted(fields), adapter.PINS[split, kind]]
    )
    return dict(**_header(adapter), role=role, split=split, binding=binding)


def project(sources, role, split, *, load_private=synthetic_private):
    """由受控方按角色单独交付。不得把 sources 一起交付。"""
    adapter = _validate(sources, ("raw", "observed"))
    kind, fields = _scope(adapter, role, split)
    if kind == "observed":
        rows = sources["observed"]
        allowed = adapter.FIELDS
    else:
        raw = sources["raw"]
        _require(
            type(raw) is dict and split in raw and set(raw) <= set(adapter.VIDEOS),
            f"{split}: missing or wrong source",
        )
        rows = raw[split]
        allowed = adapter.RAW
    return _project(adapter, role, split, rows, allowed, fields, load_private)


def synthetic_view(role, split):
    """只构造指定角色获准的单个划分。标定不生成球或监督。"""
    kind, fields = _scope(volleyball, role, split)
    rows = list(
        volleyball.rows(
            split, observed_only=kind == "observed", pose_only=kind == "pose"
        )
    )
    allowed = volleyball.FIELDS if kind == "observed" else volleyball.RAW
    if kind == "pose":
        allowed = allowed - {"ball", "ball_frames"}
    return _project(volleyball, role, split, rows, allowed, fields, synthetic_private)


def _project(adapter, role, split, rows, allowed, fields, load_private):
    _require(type(rows) is list, f"{split}: missing source rows")
    out = []
    for i, row in enumerate(rows):
        _require(
            type(row) is dict and set(row) == allowed,
            f"{split}[{i}]: unexpected source fields",
        )
        out.append({k: deepcopy(row[k]) for k in sorted(fields - {"label"})})
    # 对投影中省略的视频号、标注帧也要验源。标定不访问球值。
    kind, _ = _scope(adapter, role, split)
    if kind == "pose":
        adapter.check(
            [{k: r[k] for k in allowed - {"ball", "ball_frames"}} for r in rows],
            split,
            kind,
        )
    else:
        adapter.check(rows, split, kind)
    if role == "train":
        supervision = load_private(split)
        adapter.check(supervision, split, "labels")
        _require(len(supervision) == len(out), "Training count mismatch")
        for x, y in zip(out, supervision, strict=True):
            x["label"] = y["label"]
    view = dict(**_ticket(adapter, role, split), rows=out)
    verify_view(view, role, split)
    return view


def verify_view(view, role, split):
    """接收侧重查授权范围和每项内容，拒绝篡改、越权字段和错误顺序。"""
    adapter = _validate(view, ("role", "split", "binding", "rows"))
    kind, fields = _scope(adapter, role, split)
    ticket = _ticket(adapter, role, split)
    _require(
        all(view[k] == v for k, v in ticket.items()), "Wrong role, split or binding"
    )
    adapter.check(view["rows"], split, kind, fields=fields)
    return ticket


def _check_predictions(seal):
    adapter = _validate(seal, ("role", "split", "binding", "predictions"))
    role, split = seal["role"], seal["split"]
    _require(type(role) is str and role in _BLIND, "No prediction permission")
    ticket = _ticket(adapter, role, split)
    _require(seal["binding"] == ticket["binding"], "Wrong prediction binding")
    rows = seal["predictions"]
    members = adapter.ordered_members(split)
    _require(
        type(rows) is list and len(rows) == len(members),
        "Incomplete prediction coverage",
    )
    for i, (row, source) in enumerate(zip(rows, members, strict=True)):
        prefix = f"{split} predictions[{i}]"
        _require(
            type(row) is dict and set(row) == {"member", "scores"},
            prefix + ": unexpected fields",
        )
        _require(
            type(row["member"]) is str and row["member"] == source,
            prefix + ": wrong member",
        )
        scores = row["scores"]
        _require(
            type(scores) is list
            and len(scores) == adapter.CLASSES
            and all(
                type(v) in (float, int)
                and abs(v) <= 3.4028234663852886e38
                and isfinite(v)
                for v in scores
            ),
            prefix + ": invalid scores",
        )
    return adapter


def seal_scores(view, predictions):
    """返回完整预测和另交受控方留存的摘要，不取标签。"""
    _validate(view, ("role", "split", "binding", "rows"))
    role, split = view["role"], view["split"]
    _require(type(role) is str and role in _BLIND, "No prediction permission")
    ticket = verify_view(view, role, split)
    seal = dict(**ticket, predictions=deepcopy(predictions))
    _check_predictions(seal)
    return seal, digest(seal)


def score(seal, pin, load_private):
    """只接受受控侧首次保存的摘要。复核完整快照之后，才调用标签读取器。"""
    snapshot = deepcopy(seal)
    adapter = _check_predictions(snapshot)
    _require(
        type(pin) is str and digest(snapshot) == pin, "Bad external prediction pin"
    )
    split = snapshot["split"]
    labels = load_private(split)
    adapter.check(labels, split, "labels")
    rows = [
        dict(**row, label=label["label"])
        for row, label in zip(snapshot["predictions"], labels, strict=True)
    ]
    return dict(
        **_header(adapter), role="score", split=split, seal_sha256=pin, rows=rows
    )
