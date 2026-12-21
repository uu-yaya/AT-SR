"""V12。在同一匿名组汇齐后选取前 K。组内位置已经按视频、标注帧的数值序登记。"""

import codecs
import re
import numpy as np
from atsr.sor.independent_temporal_reference_construction import apply_offsets
from utils.io import need, save, sha
from .. import sor_topk as contract
from ..pad_contract import attempt
from ..inputs.build import fingerprint
from .handoff import _serial, only


def candidates(m, z, d):
    t, p, j = d["idx"][:, 1:].T
    slots = z["persons"][p]
    score = z["score"][t - 2, p, j]
    accepted = d["accepted"][t, p, j]
    evidence = d["has_evidence"]
    fixed = d["available"] & ~evidence
    need(
        accepted[fixed].all() and np.isfinite(score[evidence]).all(),
        "Invalid B evidence or fallback",
    )
    values = [
        (
            float(score[i]),
            int(slots[i]),
            int(t[i]),
            int(j[i]),
            int(i),
            bool(accepted[i]),
        )
        for i in np.flatnonzero(evidence)
    ]
    return m, values, int(fixed.sum())


def rank(members, blocks):
    """到达次序不参与并列处理。先校验成员一一对应，后执行一次全组排序。"""
    need(
        members
        and len({m["token"] for m in members}) == len(members)
        and all(
            type(m["position"]) is int and m["position"] == i
            for i, m in enumerate(members)
        ),
        "Invalid member order",
    )
    seen = set()
    values = []
    k = fixed = 0
    for block in blocks:
        for m, rows, total in block:
            pos = m["position"]
            need(
                0 <= pos < len(members) and m == members[pos] and pos not in seen,
                "Duplicate or mismatched member",
            )
            seen.add(pos)
            fixed += total
            for score, slot, t, j, i, accepted in rows:
                values.append((pos, i, score, slot, t, j))
                k += int(accepted)
    need(len(seen) == len(members), "Missing members before ranking")
    values.sort(key=lambda v: (-v[2], v[0], v[3], v[4], v[5]))
    return values, dict(N=len(values), K=k, M=fixed, order_sha256=fingerprint(values))


def confirm_order(order, counts):
    need(
        len(order) == counts["N"] and counts["order_sha256"] == fingerprint(order),
        "Incorrect group census or order digest",
    )
    previous = None
    for pos, _, score, slot, t, j in order:
        point = (-score, pos, slot, t, j)
        need(
            previous is None or previous < point,
            "Incorrect topk rank or duplicate point",
        )
        previous = point


def confirm_member(m, z, d, by_row, order):
    # 第二次取回原件，按原报警行独立检查排序中的分数、位置和预算。
    structural = d["available"] & d["used"].any(axis=1)
    need(len(by_row) == int(structural.sum()), "Wrong candidate census")
    for i in np.flatnonzero(structural).tolist():
        _, t, p, j = map(int, d["idx"][i])
        expected = (
            m["position"],
            i,
            float(z["score"][t - 2, p, j]),
            int(z["persons"][p]),
            t,
            j,
        )
        need(
            i in by_row and order[by_row[i] - 1] == expected, "Wrong topk rank identity"
        )
    return (
        int(structural.sum()),
        int((structural & d["decision"]).sum()),
        int((d["available"] & ~structural).sum()),
    )


def write(z, d, by_row, k):
    ranked = np.zeros(len(d["available"]), dtype=np.int64)
    for row, r in by_row.items():
        ranked[row] = r
    need(np.array_equal(ranked > 0, d["has_evidence"]), "Incomplete candidate order")
    decision = d["available"] & (ranked <= k)
    out = apply_offsets(z["raw"], d, decision)
    accepted = np.zeros_like(d["accepted"])
    accepted[tuple(d["idx"][:, 1:].T)] = decision
    with np.errstate(invalid="ignore"):
        changed = np.linalg.norm(out - z["raw"], axis=-1) > 1e-6
    need(
        not (changed & ~accepted).any() and not (accepted & ~z["observed"]).any(),
        "Invalid topk targets",
    )
    return dict(
        rank=ranked,
        decision=decision,
        accepted=accepted,
        changed=changed,
        after_offsets=out,
        observed=z["observed"],
        occupied=z["occupied"],
    )


def collect(source, members, threshold, size, reverse, rec):
    ordered = members[::-1] if reverse else members
    for start in range(0, len(members), size):
        block = []
        for m in ordered[start : start + size]:
            rec["current"] = m["token"]
            z, d = contract.member(source, m, threshold)
            with only(source / (m["token"] + ".npz")):
                block.append(candidates(m, z, d))
        yield block


def predict(ticket, name, block_size=None, reverse=False):
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)
        and base.resolve() == base
        and base.parent.name == "Verify"
        and all((base / k).resolve() == base / k for k in ("seals", "runs")),
        "Invalid topk run",
    )
    run = base / "runs" / name
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as rec, _serial:
        codecs.lookup("cp437")
        rec.update(
            schema=contract.SCHEMA,
            stage="topk",
            run=name,
            block_size=block_size,
            reverse_members=reverse,
        )
        need(block_size is None or block_size > 0, "Invalid block size")
        _, upstream, groups = contract.authorized(ticket, rec)
        source = upstream[3]["O-FB"][0]
        threshold = upstream[1]["detector"]["parameters"]["threshold"]
        idx = []
        for group in groups:
            rec["group"] = group["group"]
            members = group["members"]
            blocks = list(
                collect(
                    source, members, threshold, block_size or len(members), reverse, rec
                )
            )
            with only(ticket):
                order, counts = rank(members, blocks)
                confirm_order(order, counts)
                ranks: list[dict] = [{} for m in members]
                for n, (pos, row, *_) in enumerate(order, 1):
                    ranks[pos][row] = n
            results = []
            accepted = modified = 0
            census = np.zeros(3, dtype=np.int64)
            for m, r in zip(members, ranks, strict=True):
                token = m["token"]
                rec["current"] = token
                z, d = contract.member(source, m, threshold)
                with only(source / (token + ".npz")):
                    census += confirm_member(m, z, d, r, order)
                    out = write(z, d, r, counts["K"])
                    contract.verify_result(z, d, out, r, counts["K"])
                    accepted += int(out["accepted"].sum())
                    modified += int(out["changed"].sum())
                file = run / (token + ".npz")
                np.savez_compressed(
                    file,
                    token=token,
                    group=group["group"],
                    position=m["position"],
                    parent=m["result"],
                    **out,
                )
                results.append(dict(m, topk=sha(file)))
            need(
                census.tolist() == [counts[key] for key in ("N", "K", "M")],
                "Wrong group census",
            )
            need(
                modified <= accepted == counts["K"] + counts["M"],
                "Invalid topk write count",
            )
            idx.append(
                dict(
                    group=group["group"],
                    expected=len(members),
                    members=results,
                    **counts,
                    accepted=accepted,
                    modified=modified,
                )
            )
        rec.pop("current")
        rec.pop("group")
        rec["actual"] = sum(len(g["members"]) for g in idx)
        need(rec["expected"] == rec["actual"], "Incomplete topk outputs")
        index = run / "predictions.json"
        save(index, idx)
        seal = run / "predictions_frozen.json"
        save(seal, dict(rec, ok=True, sha256=sha(index)))
        (base / "seals").mkdir(exist_ok=True)
        with (base / "seals" / (name + ".ref")).open("x") as f:
            f.write(sha(seal) + "\n")
        return run
