"""V02。确定性合成探针只度量调度，隔离于模型准入与真实推理。"""

import json
import numpy as np

from utils.io import need, save, sha
from .. import recognition_contract as rc
from ..inputs.build import fingerprint
from ..inputs.recognition_plan import verify
from ..pad_contract import checked_json
from .handoff import only


def forward(inputs):
    """仅消费匿名合成数值批。列号的确定性函数便于检查同键重放。"""
    return ((inputs[:, None] * np.arange(3, 11) + np.arange(8) ** 2) % 251).astype(
        np.float32
    )


def emit(path, identity, calls):
    inputs = np.array([int(t[:8], 16) for t in rc.tokens()], dtype=np.int64)
    inputs += int(fingerprint(identity)[:8], 16)
    with only(path):
        scores = forward(inputs)
    need(
        scores.shape == (len(inputs), len(rc.CLASSES))
        and scores.dtype == np.float32
        and np.isfinite(scores).all(),
        "Invalid probe values",
    )
    tokens = rc.tokens()
    rows = [
        dict(token=t, scores=v, prediction=p)
        for t, v, p in zip(
            tokens, scores.tolist(), scores.argmax(1).tolist(), strict=True
        )
    ]
    member_id = fingerprint([identity, tokens])
    calls.append(
        dict(identity=identity, members_sha256=member_id, tokens=tokens, n=len(rows))
    )
    doc = dict(identity=identity, contract_id=fingerprint(rc.contract()), rows=rows)
    path.write_text(
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
    ref = dict(path=str(path), sha256=sha(path), members_sha256=member_id)
    rc.load_piece(identity, ref)
    return ref


def run(source, *, plan_sha256, out, recheck=False, rebuild=False):
    plan = checked_json(source.absolute(), plan_sha256)
    entries = verify(plan)
    if plan["blocked"] and not rebuild:
        raise ValueError(
            f"Damaged prior entries: {plan['blocked']}. Impact: {plan['affected']}. "
            f"Independent: {plan['can_continue']}"
        )
    need(
        not recheck or not (plan["missing"] or plan["blocked"]),
        "Independent recheck requires complete prior records",
    )
    calls: list[dict] = []
    actions: dict[str, list[str]] = {
        s: [] for s in ("new", "reused", "rebuilt", "rechecked")
    }
    for k in plan["ordered"]:
        item = plan["pieces"][k]
        if k in plan["reusable"] and not recheck:
            actions["reused"].append(k)
            continue
        ref = emit(out / f"probe-{fingerprint(item)}.json", item, calls)
        if recheck:
            need(entries[k]["sha256"] == ref["sha256"], f"Recheck mismatch {k}")
            actions["rechecked"].append(k)
        elif k in plan["blocked"]:
            need(entries[k]["sha256"] == ref["sha256"], f"Rebuild mismatch {k}")
            actions["rebuilt"].append(k)
        else:
            actions["new"].append(k)
        entries[k] = ref
    journal = out / "calls.json"
    save(journal, calls)
    index = out / "index.json"
    save(index, dict(contract=rc.contract(), entries=entries))
    return dict(
        plan_sha256=plan_sha256,
        index=str(index),
        index_sha256=sha(index),
        calls=str(journal),
        calls_sha256=sha(journal),
        actions=actions,
        counts={s: len(v) for s, v in actions.items()},
        forward_calls=len(calls),
        forward_members=sum(c["n"] for c in calls),
        requested_members_id=plan["members_id"],
    )
