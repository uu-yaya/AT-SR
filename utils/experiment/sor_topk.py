"""2.3 C 的公开契约。只读 B 的公开成员、封存和完整写回，私有绑定由准备与评分端核对。"""

from pathlib import Path
import json
import numpy as np

from utils.io import need, sha
from .inputs.acceptance import compare
from .inputs.build import fingerprint
from .pad_contract import ROOT, checked_ref, checked_json, key
from .predict import sor
from .predict.handoff import only
from .scoring import sor_stage

SCHEMA = "atsr.sor.topk.v1"


def version():
    # B 的预测依赖和公开封存每次由 parent 全量核验。表图汇总不参与排序。
    paths = ("sor_topk", "inputs/sor_topk", "predict/sor_topk")
    return {p: sha(ROOT / "utils/experiment" / (p + ".py")) for p in paths}


def parent(run, rec):
    need(
        run.parent.name == "runs"
        and run.parents[1].parent.name == "Verify"
        and run.resolve() == run,
        "Wrong B seal location",
    )
    proof: dict = {}
    rec["writeback"] = proof
    upstream = sor_stage.unseal([run], run.parents[1], "writeback", proof)
    return upstream


def project(groups, index, ids):
    subset = []
    for g in groups:
        if g["group"] in ids:
            ms = [dict(m, result=index[m["token"]]) for m in g["members"]]
            subset.append(dict(g, members=ms))
    need(
        subset and [g["group"] for g in subset] == ids and len(ids) == len(set(ids)),
        "Incomplete or unordered groups",
    )
    return subset


def ticket_data(groups, proof):
    return dict(
        schema=SCHEMA,
        mode="Verify",
        parent_sha256=proof["seals"]["O-FB"]["sha256"],
        groups=groups,
    )


def authorized(ticket, rec, *, rescore=False):
    base = ticket.parents[1]
    need(
        ticket.resolve() == ticket
        and base.parent.name == "Verify"
        and ticket.parent.name == "public"
        and ticket.name == key(ticket.stem) + ".json",
        "Expected topk public ticket",
    )
    ptr = base / "prepared.ref"
    with only(ptr):
        digest = checked_ref(ptr)
    path = base / "prepared.json"
    with only(path):
        reg = checked_json(path, digest)
    need(
        set(reg)
        == {
            "schema",
            "mode",
            "public",
            "private_sha256",
            "writeback_run",
            "implementation",
            "groups",
        }
        and reg["schema"] == SCHEMA
        and reg["mode"] == "Verify"
        and reg["public"] == ticket.stem,
        "Invalid topk registration",
    )
    key(reg["private_sha256"])
    if rescore:
        from .scoring.sor_legacy import check

        check("topk", reg["implementation"], version())
    else:
        compare("topk version", reg["implementation"], version())
    with only(ticket):
        doc = json.loads(ticket.read_bytes())
    compare("ticket digest", fingerprint(doc), ticket.stem)
    run = Path(reg["writeback_run"])
    upstream = parent(run, rec)
    groups = project(upstream[0], upstream[3]["O-FB"][1], reg["groups"])
    expected = ticket_data(groups, rec["writeback"])
    compare("ordered B projection", doc, expected)
    rec.update(
        public=ticket.stem,
        preparation_sha256=digest,
        implementation=reg["implementation"],
        expected=sum(g["expected"] for g in groups),
    )
    return reg, upstream, groups


def member(run, m, threshold):
    z, _ = sor.window(run.parents[1] / "public", m, threshold)
    file = run / (m["token"] + ".npz")
    with only(file):
        d = sor_stage.output(run, m, "O-FB", m["result"])
    return z, d


def verify_result(z, d, r, ranks, k):
    rank = np.zeros(d["available"].size, dtype=np.int64)
    for row, n in ranks.items():
        rank[row] = n
    need(
        r["rank"].dtype == rank.dtype
        and np.array_equal(rank, r["rank"])
        and np.array_equal(rank != 0, d["has_evidence"]),
        "Wrong topk rank",
    )
    expected = (rank > 0) & (rank <= k) | (d["available"] & ~d["has_evidence"])
    mask = np.zeros_like(z["observed"])
    mask[tuple(d["idx"][:, 1:].T)] = expected
    x = r["after_offsets"]
    need(
        set(r)
        == {
            "accepted",
            "decision",
            "changed",
            "after_offsets",
            "observed",
            "occupied",
            "rank",
        }
        and r["decision"].dtype == r["accepted"].dtype == bool
        and np.array_equal(r["decision"], expected)
        and np.array_equal(r["accepted"], mask)
        and x.dtype == np.float64
        and x.shape == z["raw"].shape
        and np.array_equal(x[mask], d["candidate_xy"][expected])
        and np.array_equal(x[~mask], z["raw"][~mask], equal_nan=True)
        and all(
            r[f].dtype == bool and np.array_equal(r[f], z[f])
            for f in ("observed", "occupied")
        ),
        "Wrong topk mask or Xoff",
    )
    with np.errstate(invalid="ignore"):
        dist = np.linalg.norm(x - z["raw"], axis=-1)
    need(
        np.isfinite(dist[mask]).all()
        and r["changed"].dtype == bool
        and np.array_equal(r["changed"], dist > 1e-6)
        and not (r["changed"] & ~mask).any(),
        "Wrong topk modifications",
    )
