"""在全部公开件验封后一次性关联评价材料。所有比例从有序成员计数还原。"""

import numpy as np

from utils.io import need, save, sha
from .. import (
    recognition_comparison as cc,
    recognition_contract as rc,
    recognition_evidence as ev,
    recognition_table as spec,
    recognition_windows as windows,
)
from ..inputs.build import fingerprint as fp
from ..inputs.recognition_comparison import generator, cases, recognition_c14
from ..mpgcn_verify import version
from ..pad_contract import key
from . import recognition_59a as base, recognition_pairing, recognition_paths
from .recognition_scores import assess


def verify(source, seal_sha256, grant_sha256):
    doc = windows.document(source, seal_sha256)
    need(
        doc["grant"]["base_generator"] == cases.generator()
        and doc["grant"]["generator"] == generator(),
        "Different input generator",
    )
    required = cc.header(doc, cc.implementation(), grant_sha256)
    data = {}
    for ident in required:
        try:
            value = spec.arrays(
                source.parent / (ident + ".npz"), doc["cases"][ident]["file"]
            )
            recognition_paths.check_case(doc, ident, value)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            jobs = [
                k for k, v in doc["ticket"]["jobs"].items() if ident in ev.task_ids(v)
            ]
            raise ValueError(f"Failed {ident} in {jobs}: {exc}") from exc
        data[ident] = value
    return doc, data


def join(doc, data, binding):
    d = windows.document(binding, doc["grant"]["binding_sha256"])
    ticket = doc["ticket"]
    need(d["ticket_sha256"] == doc["grant"]["ticket_sha256"], "Wrong binding")
    plan = cc.pieces(d["request"])
    b = d["base"]
    samples = {doc["cases"][k]["input"]: ev.observable(v) for k, v in data.items()}
    for sid, pin in d["refs"].items():
        x = spec.arrays(binding.parent / (key(sid) + ".npz"), pin)
        need(spec.observable(x) == sid and sid not in samples, "Incorrect original")
        samples[sid] = x
    need(b["conditions"] == cc.conditions(plan), "Wrong requested conditions")
    extra = d["c14"]
    need(bool(extra) == ("109" in d["request"]), "Unexpected C14 request")
    if extra:
        recognition_c14.audit(samples, b, extra)
    groups = b["windows"] | extra.get("windows", {})
    required = {r["sample"] for rows in groups.values() for r in rows}
    need(required == samples.keys(), "Observation coverage")
    proof = recognition_pairing.audit(
        {
            r["sample"]: samples[r["sample"]]
            for rows in b["windows"].values()
            for r in rows
        },
        b,
    )
    need(
        fp(proof) == d["proof"] and fp(cc.jobs(plan, groups)) == fp(ticket["jobs"]),
        "Different windows or jobs",
    )
    members = {m["token"]: m for m in d["members"]}
    need(
        len(members) == len(d["members"]) and members.keys() == set(ticket["members"]),
        "Incomplete membership",
    )
    labels = []
    for token in ticket["members"]:
        r = members[token]
        need(
            set(r) == {"token", "key", "label"}
            and token == fp(r["key"])
            and type(r["label"]) is int
            and 0 <= r["label"] < 8,
            "Wrong keyed class",
        )
        labels.append(r["label"])
    return plan, d, labels, proof, samples


def cost(rows, assignment):
    details = []
    for r in rows:
        distance = np.linalg.norm(r["fill_coordinates"] - r["xy"], axis=-1)
        take = r["trace_sor_accepted"] if "trace_sor_accepted" in r else r["accepted"]
        observed = r["observed"]
        changed = observed & (distance > 1e-6)
        need(not (changed & ~take).any(), "Changed unaccepted observation")
        details.append(
            dict(
                n=int(observed.sum()),
                modified=np.argwhere(changed).tolist(),
                distances=distance[changed].tolist(),
                unchanged=np.argwhere(take & ~changed).tolist(),
            )
        )
    n = sum(details[i]["n"] for i in assignment)
    distances = [d for i in assignment for d in details[i]["distances"]]
    clips = [j for j, i in enumerate(assignment) if details[i]["modified"]]
    return dict(
        templates=details,
        n=n,
        changed=len(distances),
        umr=len(distances) / n if n else None,
        distance_px=dict(
            mean=float(np.mean(distances)),
            median=float(np.median(distances)),
            p95=float(np.quantile(distances, 0.95)),
        )
        if distances
        else None,
        clips=clips,
        clip_count=len(clips),
        accepted_unchanged=sum(len(details[i]["unchanged"]) for i in assignment),
    )


def residuals(binding, draw, originals, full):
    details = []
    for item, x, d in zip(
        binding["windows"][f"C7/{draw}"], originals, full, strict=True
    ):
        points = binding["records"]["direction_id"][item["direction_id"]]["points"]
        rows = []
        for p in points:
            m, j, t = p["point"]
            index = (t, m, j)
            delta = d["trace_xoff"][index] - x["xy"][index]
            rows.append(
                dict(
                    point=p["point"],
                    alarm=bool(d["trace_alarm"][index]),
                    accepted=bool(d["trace_sor_accepted"][index]),
                    residual=float(np.linalg.norm(delta) / p["scale"]),
                )
            )
        details.append(rows)
    return details


def evaluate(doc, data, plan, d, labels, samples, replayed=False):
    ticket = doc["ticket"]
    ids = ticket["members"]
    assignment = ticket["assignment"]
    pieces = {}
    predictions = {}
    values = {}
    metrics = {}
    for name in plan:
        cases = ev.task_ids(ticket["jobs"][fp(name)])
        values[name] = [data[k] for k in cases]
        rows = []
        pred = []
        for i, y in zip(assignment, labels, strict=True):
            r = doc["cases"][cases[i]]
            pred.append(r["prediction"])
            rows.append(
                dict(case=cases[i], prediction=pred[-1], **assess(r["scores"], y))
            )
        pieces[name] = rows
        predictions[name] = pred
        metrics[name] = base.measures(labels, pred)

    def paired(a, b):
        p = base.compare(predictions[a], predictions[b], labels)
        p.update(
            a=a,
            b=b,
            mpca_pp=100 * (metrics[b]["mpca"] - metrics[a]["mpca"])
            if all(metrics[k]["mpca"] is not None for k in (a, b))
            else None,
        )
        return p

    def summarize(rows):
        return dict(
            rounds=rows,
            **{k: base.aggregate([r[k] for r in rows]) for k in ("pp", "mpca_pp")},
        )

    originals = [samples[r["sample"]] for r in d["base"]["windows"]["C0"]]
    result = dict(
        members=ids,
        roster=rc.roster(),
        assignment=assignment,
        classes=list(rc.CLASSES),
        records=pieces,
        metrics=metrics,
    )
    cfg = rc.config()
    table = []
    for c, m in cfg["table59b"]:
        if rc.name(m, c, None if c == "C0" else 1) not in plan:
            continue
        rows = []
        for draw in [None] if c == "C0" else cfg["draws"]:
            a, b = rc.name(m, c, draw), rc.name(rc.FULL, c, draw)
            if m in cc.CONTROLS:
                for r, f in zip(values[a], values[b], strict=True):
                    for field, v in r.items():
                        if field.startswith("pad_"):
                            ev.same(field, v, f["trace_" + field])
            item = dict(draw=draw, **paired(a, b))
            if c == "C7":
                item["offsets"] = residuals(d["base"], draw, originals, values[b])
            rows.append(item)
        table.append(dict(condition=c, method=m, **summarize(rows)))
    result["table59b"] = table
    if {"102", "105"}.intersection(d["request"]):
        clean = rc.name(rc.CLEAN, "C0", None)
        result["c0"] = {}
        for m in (cc.CONTROLS[0], rc.FULL):
            name = rc.name(m, "C0", None)
            result["c0"][m] = dict(
                **cost(values[name], assignment), pair=paired(clean, name)
            )
    if {"103", "105"}.intersection(d["request"]):
        from . import recognition_gaps

        result["gaps"] = recognition_gaps.evaluate(
            originals, assignment, values, paired, summarize, cfg
        )
    if {"107", "108", "109"}.intersection(d["request"]):
        from . import recognition_ablation

        result["table62"] = recognition_ablation.evaluate(
            cfg,
            values,
            assignment,
            predictions,
            labels,
            paired,
            summarize,
            originals,
            replayed,
        )
    return result


def replay(source, doc, receipt, digest, grant_sha256):
    from pathlib import Path

    if receipt is None:
        need(digest is None, "Unbound replay digest")
        return None
    run = windows.document(receipt, digest)
    target = Path(run["seal"])
    need(
        run["ok"] is True
        and run["entry"] == "--predict-comparison"
        and run["formal"] is False
        and run["grant_sha256"] == grant_sha256
        and run["reused"] == 0
        and run["calls"] > 0
        and target.resolve().parent == receipt.resolve().parent
        and not target.samefile(source),
        "Expected independent cold replay",
    )
    check, _ = verify(target, run["seal_sha256"], grant_sha256)
    from .recognition_ablation import reconcile

    need(
        run["calls"] == len(check["batches"])
        and run["computed"] == len(check["cases"])
        and run["scope"] == "synthetic"
        and run["formal_eligible"] is False,
        "Invalid replay invocation",
    )
    return reconcile(doc, check, digest)


def score(
    source,
    *,
    seal_sha256,
    grant_sha256,
    binding,
    out,
    replay_receipt=None,
    replay_sha256=None,
):
    doc, data = verify(source, seal_sha256, grant_sha256)
    replayed = replay(source, doc, replay_receipt, replay_sha256, grant_sha256)
    plan, d, labels, proof, samples = join(doc, data, binding)
    results = evaluate(doc, data, plan, d, labels, samples, replayed)
    files = (
        "recognition_comparison",
        "recognition_paths",
        "recognition_gaps",
        "recognition_ablation",
        "recognition_ofmr",
        "sor_blce",
        "sor_gates",
        "sor_writeback",
        "recognition_59a",
        "recognition_scores",
        "recognition_pairing",
        "ofmr_windows",
        "rmfm",
        "rmfm_bias",
        "rmfm_case",
        "rmfm_handoff",
        "rmfm_counts",
        "sor_stage",
        "sor_references",
        "pad_case_trace",
    )
    v = version(
        "utils/experiment/recognition_evidence.py",
        *(f"utils/experiment/scoring/{name}.py" for name in files),
    )
    target = out / "report.json"
    save(
        target,
        dict(
            mode="synthetic-Verify",
            schema=cc.SCHEMA,
            formal_eligible=False,
            proof=proof,
            replay_sha256=replay_sha256,
            version=v,
            seal_sha256=seal_sha256,
            grant_sha256=grant_sha256,
            **results,
        ),
    )
    return dict(
        report=str(target),
        report_sha256=sha(target),
        pieces=len(plan),
        members=len(plan) * len(labels),
        forward_calls=0,
        formal_eligible=False,
    )
