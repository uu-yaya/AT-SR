"""表 62(a/b) 的同轮核对。五列各自保留在全体成员里的位置。"""

from dataclasses import dataclass
from ..inputs.manifests import content
from ..inputs.build import fingerprint as fp
from ..pad_contract import key
import numpy as np
from utils.io import need
from .. import (
    recognition_contract as rc,
    recognition_evidence as ev,
    ofmr_contract as p4,
)
from ..inputs.paired_checks import equal
from .recognition_59a import aggregate
from .recognition_59b import round_pair, summary
from .rmfm import TOL


def distance(a, b):
    need(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        "Nonfinite coordinates",
    )
    return np.linalg.norm(a - b, axis=-1) > TOL


def changed(a, b):
    need(
        a.dtype == b.dtype == np.float32 and a.shape == b.shape,
        "Expected received float32 features",
    )
    mask = np.isfinite(a) & np.isfinite(b)
    if not mask.all():
        raise ValueError(f"Nonfinite input at {np.argwhere(~mask).tolist()}")
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) > TOL


@dataclass(frozen=True)
class Replayed:
    receipt: str
    model: str
    ticket: str
    outputs: frozenset[str]


def reconcile(doc, check, digest):
    """仅在两份封存和独立命令凭据已校验后调用。逐件核对模型、输入、批次与原始输出。"""
    key(digest)
    need(
        "execution" in doc
        and "execution" in check
        and doc["execution"]["id"] != check["execution"]["id"]
        and doc["execution"]["environment"] == check["execution"]["environment"]
        and not doc["reused"],
        "Expected two independent cold executions in the same environment",
    )
    for field in (
        "grant",
        "batches",
        "computed",
        "before",
        "after",
        "version",
        "ticket",
    ):
        need(fp(doc[field]) == fp(check[field]), f"Different replay {field}")
    need(
        not check["reused"] and doc["cases"].keys() == check["cases"].keys(),
        "Incomplete cold replay",
    )
    outputs = set()
    for ident, x in doc["cases"].items():
        other = check["cases"][ident]
        for field in (
            "method",
            "input",
            "tensor",
            "scores",
            "prediction",
            "checks",
            "call",
        ):
            need(fp(x[field]) == fp(other[field]), f"Replay differs at {ident}/{field}")
        outputs.add(fp([x["tensor"], x["scores"]]))
    return Replayed(digest, fp(doc["before"]), fp(doc["ticket"]), frozenset(outputs))


def review(x, y, replayed):
    a, b = x["features"], y["features"]
    exceeds = changed(a, b)
    if x["logits"].argmax() == y["logits"].argmax() or exceeds.any():
        return False
    need(not np.array_equal(a, b), "Different predictions for identical input")
    need(
        isinstance(replayed, Replayed)
        and all(
            fp([content(d["features"]), d["logits"].tolist()]) in replayed.outputs
            for d in (x, y)
        ),
        "Independent controlled replay required for sub-tolerance flip",
    )
    return True


def precision(pre, post, left, right):
    from .rmfm_handoff import precision as handoff

    report = handoff(pre, post)
    need(report["ok"], "Nonfinite construction or conversion")
    indices = np.argwhere(changed(left, right)[..., 0]).tolist()
    need(
        indices == report["float32"]["changed"], "C14 changed component index mismatch"
    )
    equal("C14 pre received", left, pre.astype(np.float32))
    equal("C14 post received", right, post.astype(np.float32))
    return report


def c14(original, a, b):
    from . import rmfm_bias

    for field in b.keys() - {"features", "logits"}:
        x, y = a[field], b[field]
        need(
            x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"),
            f"Different C14 upstream {field}",
        )
    pre, post = a["pre"], b["post"]
    left, right = a["features"], b["features"]
    p = precision(pre, post, left, right)
    missing = original["observed"] & ~b["observed"]
    remain = b["fill_M_remain"]
    need(
        not (missing & ~remain).any()
        and (
            not missing.any()
            or (b["trace_pad_reject"].item() == 1 and not b["trace_alarm"].any())
        ),
        "C14 skip or missing state differs",
    )
    truth = dict(
        reference=original["xy"],
        reference_observed=original["observed"],
        missing=missing,
    )
    z = dict(persons=b["persons"], source_frames=b["frames"])
    data = dict(
        xrep=b["fill_coordinates"],
        human=np.where(b["fill_post_valid"][..., None], b["fill_coordinates"], 0.0),
        remaining=remain,
        occupied=b["occupied"],
        pre=pre,
        post=post,
        ball=b["ball"][10:30],
    )
    bias = rmfm_bias.clip(dict(condition="C14"), z, truth, data)["bias"]
    return dict(
        precision=p,
        figure19b=bias,
        skipped=bool(b["trace_pad_reject"]),
        artificial=int(missing.sum()),
    )


def local(module, a, b):
    for k in p4.PADS:
        ev.same(k, a["pad_" + k], b["trace_pad_" + k])
    equal("fixed alarms", a["alarm"], b["trace_alarm"])
    if module == "ITRC":
        u, v = a["sor_available"], b["trace_sor_available"]
        equal("candidate positions", a["sor_idx"], b["trace_sor_idx"])
        common = u & v
        diff = u ^ v
        diff[common] = distance(
            a["sor_candidate_xy"][common], b["trace_sor_candidate_xy"][common]
        )
        return a["sor_idx"][diff, 1:].tolist()
    need(module == "SCG", "Unknown local ablation")
    for k in p4.SOR_FIELDS:
        x, y = a["sor_" + k], b["trace_sor_" + k]
        need(
            x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"),
            f"Changed shared evidence {k}",
        )
    return np.argwhere(distance(a["xoff"], b["trace_xoff"])).tolist()


def locations(module, rows, assignment, left, right, labels):
    pos: dict[str, list[int]] = {
        k: [] for k in ("local", "input", "prediction", "pf", "nf")
    }
    for j, (i, a, b, y) in enumerate(zip(assignment, left, right, labels, strict=True)):
        r = rows[i]
        if a != b and not r["input"] and not r.get("replayed_flip"):
            raise ValueError(f"Prediction changed without an input exceedance at {j}")
        for k, flag in zip(
            pos, (r["local"], r["input"], a != b, a != y == b, a == y != b), strict=True
        ):
            if flag:
                pos[k].append(j)
    if module == "RMFM":
        need(pos["local"] == pos["input"], "C14 changed members differ")
    return dict(indices=pos, counts={k: len(v) for k, v in pos.items()}, templates=rows)


def check_indices(detail, assignment, left, right, labels):
    """从实际位置、入网分量及判对状态分别还原五列，检查同数换件。"""
    rows = detail["templates"]
    ids = np.asarray(assignment)
    need(
        ids.dtype.kind in "iu"
        and ids.ndim == 1
        and len(ids) == len(labels)
        and ((ids >= 0) & (ids < len(rows))).all(),
        "Invalid template assignment",
    )
    a, b, y = map(np.asarray, (left, right, labels))
    need(a.shape == b.shape == y.shape == ids.shape, "Different paired members")
    masks = dict(
        local=np.asarray([bool(r["positions"]) for r in rows])[ids],
        input=np.asarray([r["components"] > 0 for r in rows])[ids],
        prediction=a != b,
        pf=(a != y) & (b == y),
        nf=(a == y) & (b != y),
    )
    need(
        detail["indices"].keys() == detail["counts"].keys() == masks.keys(),
        "Incomplete table 62(b)",
    )
    for field, mask in masks.items():
        expected = np.flatnonzero(mask).tolist()
        need(
            fp(detail["indices"][field]) == fp(expected)
            and fp(detail["counts"][field]) == fp(len(expected)),
            f"Wrong table 62(b) {field} membership",
        )


def pair(a, b, draw, labels, left, right):
    record = round_pair(a, b, draw, labels, left, right, rc.tokens(), rc.roster())
    need(
        record["pp"] == 100 * (record["pf"] - record["nf"]) / len(labels),
        "Wrong full minus ablated direction",
    )
    return record


def evaluate(cfg, values, assignment, predictions, labels, originals, replayed):
    table = []
    for module, conditions in cfg["table61"].items():
        method = "w/o " + module
        for c in conditions:
            if rc.name(method, c, 1) not in values:
                continue
            rounds = []
            for draw in cfg["draws"]:
                a, b = rc.name(method, c, draw), rc.name(rc.FULL, c, draw)
                rows = []
                for orig, x, y in zip(originals, values[a], values[b], strict=True):
                    diff = changed(x["features"], y["features"])
                    detail = {}
                    if module == "OFMR":
                        from . import recognition_ofmr

                        detail["figure18a"] = recognition_ofmr.clip(orig, x, y)
                        indices = [
                            p["point"]
                            for p in detail["figure18a"]["missing"]
                            if p["changed"]
                        ]
                    elif module == "RMFM":
                        detail = c14(orig, x, y)
                        indices = detail["precision"]["float32"]["changed"]
                    else:
                        indices = local(module, x, y)
                    tiny = review(x, y, replayed)
                    if tiny:
                        delta = x["features"].astype(float) - y["features"]
                        detail["sub_tolerance"] = dict(
                            index=np.argwhere(delta != 0).tolist(),
                            difference=delta[delta != 0].tolist(),
                            receipt=replayed.receipt,
                            model=replayed.model,
                            ticket=replayed.ticket,
                        )
                    rows.append(
                        dict(
                            local=bool(indices),
                            positions=indices,
                            input=bool(diff.any()),
                            components=int(diff.sum()),
                            replayed_flip=tiny,
                            **detail,
                        )
                    )
                detail = locations(
                    module, rows, assignment, predictions[a], predictions[b], labels
                )
                if module == "OFMR":
                    clean = rc.name(rc.CLEAN, "C0", None)
                    raw = rc.name(rc.RAW, c, draw)
                    detail["figure18a"] = recognition_ofmr.totals(rows, assignment)
                    if clean in predictions and raw in predictions:
                        detail["figure18b"] = dict(
                            original=clean,
                            raw=raw,
                            **recognition_ofmr.subset(
                                predictions[clean],
                                predictions[raw],
                                predictions[a],
                                predictions[b],
                                labels,
                            ),
                        )
                    else:
                        detail["figure18b"] = dict(
                            status="not_requested", requires=[clean, raw]
                        )
                check_indices(
                    detail, assignment, predictions[a], predictions[b], labels
                )
                paired = pair(a, b, draw, labels, predictions[a], predictions[b])
                for k, field in [("prediction", "changed"), ("pf", "pf"), ("nf", "nf")]:
                    need(
                        detail["counts"][k] == paired[field],
                        "Different classification counts",
                    )
                rounds.append(dict(**paired, **detail))
            counts = {
                k: aggregate([r["counts"][k] for r in rounds])
                for k in rounds[0]["counts"]
            }
            table.append(
                dict(
                    module=module,
                    condition=c,
                    control=method,
                    full=rc.FULL,
                    counts=counts,
                    interval=dict(status="pending", comparison=f"62/{c}/{module}"),
                    **summary(rounds),
                )
            )
    return table
