"""表 59(a)。先验所有公开预测，再做授权配对和整数计数。"""

from statistics import fmean, stdev

import numpy as np
from utils.io import need, save, sha
from .. import (
    recognition_table as spec,
    recognition_evidence as ev,
    recognition_contract as rc,
)
from .. import recognition_windows as windows
from ..inputs.build import fingerprint as fp
from ..inputs.recognition_cases import generator
from ..mpgcn_verify import version
from . import recognition
from .recognition_pairing import audit
from .recognition_scores import assess


def verify(source, seal_sha256, grant_sha256):
    doc = windows.document(source, seal_sha256)
    need(doc["grant"]["generator"] == generator(), "Input generation version differs")
    required = ev.header(doc, spec.implementation(), grant_sha256)
    samples: dict = {}
    for ident, (_, sid) in required.items():
        try:
            data = spec.arrays(
                source.parent / (ident + ".npz"), doc["cases"][ident]["file"]
            )
            ev.check_case(doc, ident, data)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            affected = [
                k
                for k, job in doc["ticket"]["jobs"].items()
                if ident in ev.task_ids(job)
            ]
            raise ValueError(f"Case {ident} in {affected}: {exc}") from exc
        samples.setdefault(sid, ev.observable(data))
    return doc, samples


def join(doc, samples, path):
    d = windows.document(path, doc["grant"]["binding_sha256"])
    ticket = doc["ticket"]
    need(d["ticket_sha256"] == doc["grant"]["ticket_sha256"], "Wrong private ticket")
    proof = audit(samples, d)
    cs = d["conditions"]
    need(
        fp(proof) == d["proof"]
        and fp(spec.table_jobs(cs, d["windows"])) == fp(ticket["jobs"]),
        "Different approved population, draws or jobs",
    )
    members = {r["token"]: r for r in d["members"]}
    need(
        set(members) == set(ticket["members"]) and len(members) == len(d["members"]),
        "Private members differ",
    )
    labels = []
    for token in ticket["members"]:
        r = members[token]
        need(
            set(r) == {"token", "key", "label"}
            and token == fp(r["key"])
            and type(r["label"]) is int
            and 0 <= r["label"] < len(rc.CLASSES),
            f"Invalid key or class for {token}",
        )
        labels.append(r["label"])
    return cs, members, labels, proof


def measures(labels, pred):
    counts, matrix = recognition.measures(labels, pred)
    n = counts["n"]
    support = matrix.sum(axis=1)
    return dict(
        n=n,
        correct=counts["correct"],
        matrix=matrix.tolist(),
        support=support.tolist(),
        mca=counts["correct"] / n,
        mpca=float(np.mean(matrix.diagonal() / support)) if support.all() else None,
        undefined=np.flatnonzero(support == 0).tolist(),
    )


def compare(left, right, labels):
    a, b, y = map(np.asarray, (left, right, labels))
    need(a.shape == b.shape == y.shape and len(y) > 0, "Incomplete pair")
    p = recognition.paired(y, a, b)
    net = p["net_correct"]
    return dict(
        n=p["n"],
        left=p["left_correct"],
        right=p["right_correct"],
        pf=p["wrong_to_correct"],
        nf=p["correct_to_wrong"],
        changed=p["prediction_changed"],
        wrong_to_wrong=p["wrong_to_different_wrong"],
        net=net,
        pp=p["delta_accuracy_pp"],
    )


def aggregate(values):
    if any(v is None for v in values):
        return dict(n=0, mean=None, sd=None, reason="missing class")
    return dict(
        n=len(values), mean=fmean(values), sd=stdev(values) if len(values) > 1 else None
    )


def row(c, labels, predictions, metrics):
    clean = rc.name(rc.CLEAN, "C0", None)
    draws = []
    for draw in [None] if c == "C0" else rc.config()["draws"]:
        raw = clean if draw is None else rc.name(rc.RAW, c, draw)
        full = rc.name(rc.FULL, c, draw)
        original, a, b = [predictions[n] for n in [clean, raw, full]]
        loss = compare(original, a, labels)
        gain = compare(a, b, labels)
        total = compare(original, b, labels)
        need(
            loss["net"] + gain["net"] == total["net"],
            f"Inconsistent comparison {c}/{draw}",
        )
        draws.append(
            dict(
                draw=draw,
                clean=clean,
                raw=raw,
                full=full,
                raw_minus_clean=loss,
                full_minus_raw=gain,
                full_minus_clean=total,
                loss_pp=-loss["pp"],
                gain_pp=gain["pp"],
            )
        )
    stats = {
        stage: {
            m: aggregate([metrics[r[stage]][m] for r in draws]) for m in ("mca", "mpca")
        }
        for stage in ("clean", "raw", "full")
    }
    for key in ("raw_minus_clean", "full_minus_raw", "full_minus_clean"):
        stats[key + "_pp"] = aggregate([r[key]["pp"] for r in draws])
    stats["loss_pp"] = aggregate([r["loss_pp"] for r in draws])
    return dict(condition=c, rounds=draws, summary=stats)


def sampling_compare(table):
    if not {"C4", "C13"} <= table.keys():
        return None
    draws = []
    for a, b in zip(table["C4"]["rounds"], table["C13"]["rounds"], strict=True):
        need(a["draw"] == b["draw"], "Different draws")
        p, q = a["full_minus_raw"], b["full_minus_raw"]
        n = p["n"]
        need(n == q["n"], "Inconsistent sample sizes")
        raw = p["left"] - q["left"]
        full = p["right"] - q["right"]
        delta = p["net"] - q["net"]
        need(full - raw == delta, "Group gap identity")
        draws.append(
            dict(
                draw=a["draw"],
                n=n,
                raw_net=raw,
                full_net=full,
                delta_net=delta,
                raw_pp=100 * raw / n,
                full_pp=100 * full / n,
                delta_pp=100 * delta / n,
                abs_raw_pp=100 * abs(raw) / n,
                abs_full_pp=100 * abs(full) / n,
                abs_change_pp=100 * (abs(full) - abs(raw)) / n,
            )
        )
    summary = {
        k: aggregate([r[k] for r in draws]) for k in draws[0] if k.endswith("_pp")
    }
    return dict(
        direction="C4-C13",
        rounds=draws,
        summary=summary,
        abs_mean_raw_pp=abs(summary["raw_pp"]["mean"]),
        abs_mean_full_pp=abs(summary["full_pp"]["mean"]),
    )


def evaluate(doc, cs, labels):
    ticket = doc["ticket"]
    metrics = {}
    detail = {}
    predictions = {}
    for name in spec.pieces(cs):
        # 成员和方法份两级独立索引，共用的四路输入与原始八类得分由封存引用定位。
        ids = ev.task_ids(ticket["jobs"][fp(name)])
        rows = {}
        pred = []
        for token, i, y in zip(
            ticket["members"], ticket["assignment"], labels, strict=True
        ):
            case = ids[i]
            result = doc["cases"][case]
            pred.append(result["prediction"])
            rows[token] = dict(
                case=case, prediction=pred[-1], **assess(result["scores"], y)
            )
        predictions[name] = pred
        detail[name] = rows
        metrics[name] = measures(labels, pred)
        need(
            len(rows) == len(labels)
            and sum(r["correct"] for r in rows.values()) == metrics[name]["correct"],
            f"Invalid member coverage for {name}",
        )
    table = {c: row(c, labels, predictions, metrics) for c in cs}
    return dict(
        metrics=metrics,
        records=detail,
        table59a=table,
        sampling_compare=sampling_compare(table),
    )


def score(source, *, seal_sha256, grant_sha256, binding, out):
    doc, samples = verify(source, seal_sha256, grant_sha256)
    cs, members, labels, proof = join(doc, samples, binding)
    result = evaluate(doc, cs, labels)
    files = (
        "recognition",
        "recognition_scores",
        "recognition_59a",
        "recognition_pairing",
        "ofmr_windows",
        "ofmr_upstream",
        "rmfm",
        "pad_case_trace",
    )
    v = version(
        "utils/experiment/recognition_evidence.py",
        *(f"utils/experiment/scoring/{n}.py" for n in files),
        "utils/experiment/inputs/reconstruction.py",
        "utils/experiment/inputs/paired_checks.py",
    )
    p = out / "report.json"
    save(
        p,
        dict(
            schema=spec.SCHEMA,
            mode="synthetic-Verify",
            formal_eligible=False,
            seal_sha256=seal_sha256,
            grant_sha256=grant_sha256,
            version=v,
            members=members,
            classes=list(rc.CLASSES),
            proof=proof,
            **result,
        ),
    )
    pieces = len(result["records"])
    return dict(
        report=str(p),
        report_sha256=sha(p),
        seal_sha256=seal_sha256,
        grant_sha256=grant_sha256,
        pieces=pieces,
        members=pieces * len(members),
        pairs=proof["pairs"],
        template_pairs=proof["template_pairs"],
        conditions=cs,
        forward_calls=0,
        formal_eligible=False,
    )
