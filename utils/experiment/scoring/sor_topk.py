"""V12 独立验封。由 B、PAD 和数值顺序重建名次，核对整轮写回后才连接私有身份。"""

import codecs
from pathlib import Path
import numpy as np
from utils.io import need, save, sha
from . import sor_receipt
from .. import sor_topk as contract
from ..sor_topk import verify_result
from ..inputs import sor_topk as preparation
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..inputs.pad import token
from ..pad_contract import arrays, arrays_id, attempt, checked_ref, checked_json, key
from ..predict.handoff import _serial
from .sor_writeback import full_result


def census(source, members, threshold, rec):
    rows = []
    k = fixed = 0
    for position, m in enumerate(members):
        rec["current"] = m["token"]
        z, d = contract.member(source, m, threshold)
        available = d["available"]
        structural = d["used"].any(axis=1) & available
        compare("evidence", structural.tolist(), d["has_evidence"].tolist())
        fixed += int((available & ~structural).sum())
        for i in np.flatnonzero(structural).tolist():
            t, p, j = map(int, d["idx"][i, 1:])
            k += int(d["accepted"][t, p, j])
            rows.append(
                (
                    position,
                    i,
                    float(z["score"][t - 2, p, j]),
                    int(z["persons"][p]),
                    t,
                    j,
                )
            )
    if rows:
        pos, _, scores, slots, frames, joints = zip(*rows, strict=True)
        permutation = np.lexsort((joints, frames, slots, pos, -np.asarray(scores)))
        rows = [rows[i] for i in permutation]
    return rows, k, fixed


def verify_group(run, g, index, source, threshold, rec):
    members = g["members"]
    compare("group", index["group"], g["group"])
    compare("size", index["expected"], g["expected"])
    need(len(members) == len(index["members"]), "Incomplete topk group")
    order, k, fixed = census(source, members, threshold, rec)
    ranks: list[dict] = [{} for _ in members]
    for n, (pos, i, *_) in enumerate(order, 1):
        ranks[pos][i] = n
    counts = dict(N=len(order), K=k, M=fixed, order_sha256=fingerprint(order))
    accepted = modified = full_writes = full_changes = 0
    clips = []
    for m, item, by_row in zip(members, index["members"], ranks, strict=True):
        label = m["token"]
        rec["current"] = label
        compare("member", item, dict(m, topk=key(item["topk"])))
        z, d = contract.member(source, m, threshold)
        data = arrays(run / (label + ".npz"), item["topk"])
        for field, value in (
            ("token", label),
            ("group", g["group"]),
            ("position", m["position"]),
            ("parent", m["result"]),
        ):
            compare(field, data.pop(field).item(), value)
        verify_result(z, d, data, by_row, k)
        accepted += int(data["accepted"].sum())
        modified += int(data["changed"].sum())
        full_writes += int(d["accepted"].sum())
        full_changes += int(d["changed"].sum())
        clips.append(
            dict(
                item,
                group=g["group"],
                full_id=fingerprint([label, m["sha256"], arrays_id(full_result(d))]),
                full_changes=int(d["changed"].sum()),
                topk_changes=int(data["changed"].sum()),
                ranks=data["rank"].tolist(),
                fallback=np.flatnonzero(d["available"] & ~d["has_evidence"]).tolist(),
                full_rows=np.flatnonzero(d["decision"]).tolist(),
                topk_rows=np.flatnonzero(data["decision"]).tolist(),
            )
        )
    need(
        accepted == full_writes == k + fixed
        and max(modified, full_changes) <= accepted,
        "Wrong matched write budget",
    )
    counts.update(accepted=accepted, modified=modified)
    compare("verified topk index", index, dict(g, members=index["members"], **counts))
    return dict(
        group=g["group"], members=len(members), full_changes=full_changes, **counts
    ), clips


def unseal(run, base, rec):
    digest = checked_ref(base / "seals" / (run.name + ".ref"))
    seal = checked_json(run / "predictions_frozen.json", digest)
    rec.update(
        schema=contract.SCHEMA,
        stage="topk",
        formal=False,
        seal_sha256=digest,
        scoring_sha256=sha(__file__),
    )
    need(
        seal["run"] == run.name
        and seal["entry"] == "atsr-predict"
        and seal["ok"] is True,
        "Invalid topk seal",
    )
    ticket = base / "public" / (key(seal["public"]) + ".json")
    reg, upstream, groups = contract.authorized(ticket, rec, rescore=True)
    for k in (
        "schema",
        "mode",
        "stage",
        "preparation_sha256",
        "writeback",
        "implementation",
        "expected",
        "public",
    ):
        compare(k, seal[k], rec[k])
    compare("actual", seal["actual"], rec["expected"])
    idx = checked_json(run / "predictions.json", seal["sha256"])
    compare(
        "sealed inventory",
        sorted(p.name for p in run.glob("*.npz")),
        sorted(m["token"] + ".npz" for g in groups for m in g["members"]),
    )
    source = upstream[3]["O-FB"][0]
    rounds = {}
    details = []
    for g, item in zip(groups, idx, strict=True):
        rec["group"] = g["group"]
        summary, clips = verify_group(
            run,
            g,
            item,
            source,
            upstream[1]["detector"]["parameters"]["threshold"],
            rec,
        )
        rounds[g["group"]] = summary
        details.extend(clips)
    rec.pop("current")
    rec.pop("group")
    return reg, upstream, groups, rounds, details


def score(run, private, output_root=None, comparison=None):
    run = run.absolute()
    base = run.parents[1]
    need(
        run.resolve() == run
        and run.parent.name == "runs"
        and base.parent.name == "Verify"
        and private.absolute() == base / "private.json"
        and (base / "scores").resolve() == base / "scores",
        "Wrong topk binding",
    )
    dest = sor_receipt.destination(run, output_root)
    with attempt(dest, "atsr-score") as rec:
        with _serial:
            codecs.lookup("cp437")
            reg, upstream, groups, rounds, details = unseal(run, base, rec)
        prepared = preparation.bind(
            private.absolute(), reg, upstream, groups, rec["writeback"]
        )
        src = prepared["source"]
        ref = src["batch"]
        roster = {
            token(x): x
            for x in checked_json(Path(ref["path"]), ref["sha256"])["inputs"]
        }
        for c in details:
            row = roster[c["token"]]
            c.update(
                {
                    k: row[k]
                    for k in (
                        "video",
                        "anchor",
                        "condition",
                        "draw",
                        "seed",
                        "input_id",
                        "source_id",
                    )
                }
            )
        rows = [dict(rounds[g["group"]], **g) for g in src["groups"]]
        detail = dest / "clips.json"
        save(detail, details)
        path = dest / "verification.json"
        return sor_receipt.publish(
            path,
            dict(
                rec,
                ok=True,
                actual=len(details),
                config=prepared["config"],
                config_sha256=prepared["config_sha256"],
                source=src,
                scope=prepared["config"]["scope"],
                details=str(detail),
                details_sha256=sha(detail),
                report=dict(rounds=rows),
            ),
            comparison,
        )
