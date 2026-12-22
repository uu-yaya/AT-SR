"""F06 合成 SOR。只接 F05 已验封完整 PAD。评分前不接入 F03 私有材料。"""

from copy import deepcopy
from pathlib import Path

import numpy as np

from atsr.pipeline import _config
from utils.io import need, sha
from . import preflight_pad as pad
from . import sor_topk as topk_contract
from .inputs.acceptance import compare
from .preflight import digest
from .predict import sor, sor_gates, sor_stage, sor_sweep, sor_topk, sor_writeback
from .scoring import sor_gates as check_gates
from .scoring import sor_stage as check_direct
from .scoring import sor_sweep as check_sweep
from .scoring import sor_writeback as check_write

_MAIN = {"C0", "C3", "C4", "C5", "C6", "C7"}
_EXTRA = {"C1", "C2", "C14"}
_DIRECT = {"C4", "C5", "C6"}
_GATE = _DIRECT | {"C0"}


def _version():
    cfg = _config()
    need(
        cfg["offset"]["max_span"] == 6 and cfg["gate"]["threshold"] == 0.18359375,
        "Expected frozen SOR span and threshold",
    )
    return digest(
        [
            sor_writeback.version(),
            sor_sweep.version(),
            sha(Path(__file__)),
            topk_contract.version(),
        ]
    )


def _layout(pad_seal, pad_pin, supplement):
    request = pad.verify_pad(pad_seal, pad_pin)
    split = request["split"]
    need(
        type(supplement) is bool and (not supplement or split == "test"),
        "Only test can supplement F07",
    )
    versions = request["versions"]
    groups = []
    for i, (c, d) in enumerate(versions):
        if c not in _MAIN and not (supplement and c in _EXTRA):
            continue
        source = (
            "A2"
            if split == "validation"
            else "F07"
            if c in _EXTRA
            else "C7"
            if c == "C7"
            else "P2"
        )
        items = pad_seal["rows"][i :: len(versions)]
        tokens = [it["token"] for it in items]
        metadata = dict(
            group=digest(tokens),
            condition=c,
            draw=d,
            source=source,
            members=len(tokens),
        )
        groups.append((metadata, items))
    counts = {
        s: sum(meta["source"] == s for meta, _ in groups)
        for s in ("A2", "P2", "C7", "F07")
    }
    expected = (
        (10, 0, 0, 0) if split == "validation" else (0, 13, 3, 9 if supplement else 0)
    )
    need(tuple(counts.values()) == expected, "Incomplete SOR matrix")
    header = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        split=split,
        supplement=supplement,
        version=_version(),
        pad_pin=pad_pin,
        manifest_pin=pad_seal["source"]["manifest_pin"],
        sample_size=request["sample_size"],
        counts=counts,
    )
    return request, header, groups


def full_window(z):
    """在 F05 验封后的 B 轨迹上补建一窗完整 SCG。没有 G0 或评价输入。"""
    need(set(z) == sor.TRACE_KEYS and z["scheme"].item() == "B", "Expected full PAD-G")
    return sor_gates.compute(z, sor.full_alarm(z), "full")


def _produce(meta, item):
    z = item["B"]
    alarm = sor.full_alarm(z)
    row = dict(token=item["token"], pad_sha256=pad._pin(z))
    if meta["source"] == "A2":
        row["sweep"] = sor_sweep.compute(z, alarm, "O-FB")
    elif meta["source"] == "F07":
        row["full"] = full_window(z)
    else:
        b = row["writeback"] = sor_writeback.compute(z, alarm, "O-FB")
        if meta["condition"] in _DIRECT:
            row["direct"] = {
                m: sor_stage.compute(z, alarm, m) for m in ("O0", "O2", "O-FB")
            }
        if meta["condition"] in _GATE:
            # 三种门控使用同一批候选与证据，另存两种对照的写回部分。
            evidence = check_gates._evidence(check_write.full_result(b))
            for name in ("limb", "retain"):
                gated = sor_gates.write(z, evidence, name)
                row[name] = {k: gated[k] for k in check_gates.WRITTEN}
    return row


def _topk(rows, items):
    members = [dict(token=row["token"], position=i) for i, row in enumerate(rows)]
    block = [
        sor_topk.candidates(member, item["B"], row["writeback"])
        for member, item, row in zip(members, items, rows, strict=True)
    ]
    order, counts = sor_topk.rank(members, [block])
    ranks = [{} for _ in rows]
    for rank, (pos, index, *_) in enumerate(order, 1):
        ranks[pos][index] = rank
    for row, item, by_row in zip(rows, items, ranks, strict=True):
        row["topk"] = sor_topk.write(item["B"], row["writeback"], by_row, counts["K"])
    return counts


def _build(meta, items):
    rows = [_produce(meta, item) for item in items]
    budget = _topk(rows, items) if meta["source"] in ("P2", "C7") else None
    return dict(meta=meta, rows=rows, budget=budget)


def seal_sor(pad_seal, pad_pin, *, supplement=False):
    """封存验证 A2 或测试 16 组。测试另选补齐 9 组供缺失恢复。"""
    _, header, groups = _layout(pad_seal, pad_pin, supplement)
    output = [_build(meta, items) for meta, items in groups]
    seal = dict(**header, groups=deepcopy(output))
    need(pad._pin(pad_seal) == pad_pin, "PAD source mutated")
    return seal, pad._pin(seal)


def _audit_budget(rows, items, budget):
    # 由所有片段的原分数、槽位和证据复核全组次序，不取封存中的候选排名。
    order = []
    k = fixed = 0
    for pos, (row, item) in enumerate(zip(rows, items, strict=True)):
        z = item["B"]
        b = row["writeback"]
        mask = b["used"].any(axis=1) & b["available"]
        fixed += int((b["available"] & ~mask).sum())
        for i in np.flatnonzero(mask).tolist():
            _, t, p, j = map(int, b["idx"][i])
            k += int(b["accepted"][t, p, j])
            order.append(
                (pos, i, float(z["score"][t - 2, p, j]), int(z["persons"][p]), t, j)
            )
    if order:
        pos, _, scores, slots, frames, joints = zip(*order, strict=True)
        order = [
            order[i]
            for i in np.lexsort((joints, frames, slots, pos, -np.asarray(scores)))
        ]
    compare(
        "N/K/M budget",
        budget,
        dict(N=len(order), K=k, M=fixed, order_sha256=digest(order)),
    )
    ranks = [{} for _ in rows]
    for rank, (pos, i, *_) in enumerate(order, 1):
        ranks[pos][i] = rank
    for row, item, expected in zip(rows, items, ranks, strict=True):
        topk_contract.verify_result(
            item["B"], row["writeback"], row["topk"], expected, k
        )
    need(
        sum(int(r["topk"]["accepted"].sum()) for r in rows) == k + fixed,
        "Invalid matched writes",
    )


def _verify_row(meta, row, item):
    z = item["B"]
    alarm = sor.full_alarm(z)
    need(
        row.get("token") == item["token"] and row.get("pad_sha256") == pad._pin(z),
        "Wrong PAD member",
    )
    expected = {"token", "pad_sha256"}
    if meta["source"] == "A2":
        expected.add("sweep")
    elif meta["source"] == "F07":
        expected.add("full")
    else:
        expected.update(("writeback", "topk"))
        if meta["condition"] in _DIRECT:
            expected.add("direct")
        if meta["condition"] in _GATE:
            expected.update(("limb", "retain"))
    need(row.keys() == expected, "Missing or unregistered SOR fields")
    if meta["source"] == "A2":
        check_sweep.check(z, alarm, row["sweep"])
    elif meta["source"] == "F07":
        check_gates.check(z, alarm, row["full"], "full")
    else:
        b = row["writeback"]
        check_write.check(z, alarm, b)
        if meta["condition"] in _DIRECT:
            need(
                set(row["direct"]) == {"O0", "O2", "O-FB"}, "Incomplete direct controls"
            )
            for method, d in row["direct"].items():
                check_direct.validate(z, alarm, dict(d), method)
        if meta["condition"] in _GATE:
            evidence = check_gates._evidence(check_write.full_result(b))
            for name in ("limb", "retain"):
                need(row[name].keys() == check_gates.WRITTEN, "Invalid gate controls")
                check_gates.check(z, alarm, evidence | row[name], name)


def verify_sor(seal, pin, pad_seal, pad_pin):
    """只读验封。完整复核上游、版本、成员和逐点写回，未使用任何评分参照。"""
    need(
        type(seal) is dict and type(pin) is str and pad._pin(seal) == pin,
        "Unsealed or damaged SOR",
    )
    request, header, schedule = _layout(pad_seal, pad_pin, seal.get("supplement"))
    compare("SOR binding", {k: v for k, v in seal.items() if k != "groups"}, header)
    need(type(seal.get("groups")) is list, "Missing SOR groups")
    for g, (meta, items) in zip(seal["groups"], schedule, strict=True):
        need(set(g) == {"meta", "rows", "budget"}, "Invalid SOR group")
        compare("SOR group", g["meta"], meta)
        for row, item in zip(g["rows"], items, strict=True):
            _verify_row(meta, row, item)
        if meta["source"] in ("P2", "C7"):
            _audit_budget(g["rows"], items, g["budget"])
        else:
            need(g["budget"] is None, "Unexpected topk scope")
    return request


def supplement_sor(seal, pin, pad_seal, pad_pin):
    """验原 16 组，只新增 C1、C2、C14。返回独立新封存和新指纹。"""
    request = verify_sor(seal, pin, pad_seal, pad_pin)
    need(
        request["split"] == "test" and not seal["supplement"],
        "Expected original test SOR",
    )
    _, header, groups = _layout(pad_seal, pad_pin, True)
    prior = {g["meta"]["group"]: g for g in seal["groups"]}
    output = [
        _build(meta, items) if meta["source"] == "F07" else prior[meta["group"]]
        for meta, items in groups
    ]
    extended = dict(**header, groups=deepcopy(output))
    need(pad._pin(pad_seal) == pad_pin, "PAD source mutated")
    return extended, pad._pin(extended)


def sor_handoff(seal, pin, pad_seal, pad_pin):
    """按 F05 token 交付完整方案和原球，不将全写、等量或评价记录交给 F07。"""
    request = verify_sor(seal, pin, pad_seal, pad_pin)
    need(request["split"] == "test", "Validation A2 has no test handoff")
    lookup = {r["token"]: r for r in pad_seal["rows"]}
    out = {}
    for g in seal["groups"]:
        for r in g["rows"]:
            item = lookup[r["token"]]
            full = (
                r["full"]
                if g["meta"]["source"] == "F07"
                else check_write.full_result(r["writeback"])
            )
            need(full["scheme"].item() == "full", "Expected complete SCG writeback")
            out[r["token"]] = deepcopy(
                dict(trace=item["B"], ball=item["ball"], full=full)
            )
    return out


def score_sor(seal, pin, pad_seal, pad_pin, load_private):
    """先验全部封存，再关联同批 F03 私有真值。"""
    from .preflight_sor_score import evaluate

    snapshot = deepcopy(seal)
    source = deepcopy(pad_seal)
    request = verify_sor(snapshot, pin, source, pad_pin)
    return evaluate(snapshot, pin, source, request, load_private())


def verify_report(report, seal, pin, pad_seal, pad_pin, load_private):
    rebuilt = score_sor(seal, pin, pad_seal, pad_pin, load_private)
    need(
        digest(report) == digest(rebuilt),
        "SOR report differs from denominators or verified decisions",
    )
    return rebuilt
