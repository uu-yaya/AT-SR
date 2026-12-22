"""在全部公开件验封后一次性关联评价材料。所有比例从有序成员计数还原。"""

import numpy as np

from utils.io import need, save, sha
from .. import (
    recognition_comparison as cc,
    recognition_execution as execution,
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


def original_observations(source, doc, data, scopes):
    """原始预测与共用观测分开。某个预测损坏时仍可取同一输入的已核观测。"""
    job = doc["ticket"]["jobs"].get(fp(rc.name(rc.CLEAN, "C0", None)))
    if not job:
        return []
    covered = {doc["cases"][k]["input"] for k in data}
    shared = []
    for i, sid in enumerate(job["inputs"]):
        if sid in covered:
            continue
        unavailable = []
        for ident, row in doc["cases"].items():
            if row["input"] != sid:
                continue
            try:
                arr = spec.arrays(source.parent / (ident + ".npz"), row["file"])
                obs = ev.observable(arr)
                need(spec.observable(obs) == sid, "Different reference")
            except (ValueError, OSError, TypeError, IndexError, KeyError) as exc:
                unavailable.append(
                    dict(case=ident, method=row.get("method"), reason=str(exc))
                )
                continue
            data[ident] = obs
            covered.add(sid)
            break
        else:
            shared.append(
                dict(
                    case=sid,
                    template=i,
                    rows=sorted(scopes),
                    reason="Missing original observation",
                    sources=unavailable,
                )
            )
    return shared


def verify(
    source, seal_sha256, grant_sha256, *, scopes=None, out=None, joint_intervals=False
):
    doc = windows.document(source, seal_sha256)
    need(
        doc["grant"]["base_generator"] == cases.generator()
        and ("execution" not in doc or doc["grant"]["generator"] == generator()),
        "Different input generator",
    )
    required = cc.header(doc, cc.implementation(), grant_sha256, read_only=True)
    jobs = doc["ticket"]["jobs"]
    errors = []
    if scopes is not None:
        affected: dict = {}
        for group, selected in scopes.items():
            for name in selected:
                if joint_intervals and fp(name) not in jobs:
                    errors.append(
                        dict(case=name, rows=[group], reason="Missing prediction")
                    )
                    continue
                need(fp(name) in jobs, f"Missing prediction for {group}: {name}")
                for ident in ev.task_ids(jobs[fp(name)]):
                    affected.setdefault(ident, set()).add(group)
        required = {k: v for k, v in required.items() if k in affected}
    data = {}
    for ident in required:
        try:
            value = spec.arrays(
                source.parent / (ident + ".npz"), doc["cases"][ident]["file"]
            )
            recognition_paths.check_case(doc, ident, value)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            if scopes is None:
                failed = [k for k, v in jobs.items() if ident in ev.task_ids(v)]
                raise ValueError(f"Failed {ident} in {failed}: {exc}") from exc
            errors.append(
                dict(case=ident, rows=sorted(affected[ident]), reason=str(exc))
            )
            continue
        data[ident] = value
    shared = (
        original_observations(source, doc, data, scopes)
        if scopes is not None and not joint_intervals
        else []
    )
    errors.extend(shared)
    if errors:
        blocked = {r for e in errors for r in e["rows"]}
        remaining = sorted(set(scopes) - blocked)
        # 区间共用抽样矩阵，只能整体重验。表 59(b) 和表 62 保留逐行复评。
        recovery = (
            dict(not_directly_affected=remaining, requires_full_interval_recheck=True)
            if joint_intervals
            else dict(retry_separately=remaining)
        )
        save(
            out / "blocked.json",
            dict(
                seal_sha256=seal_sha256,
                errors=errors,
                first=errors[0],
                shared=shared,
                blocked=sorted(blocked),
                **recovery,
            ),
        )
        reason = "; shared original observation unavailable" if shared else ""
        raise ValueError(f"Failed {errors[0]['case']} in {sorted(blocked)}{reason}")
    return doc, data


def project(base, plan):
    cs = cc.conditions(plan)
    groups = {k: base["windows"][k] for k in spec.scope(cs)}
    ids: dict[str, set[str]] = {k: set() for k in ("miss_id", "off_id", "direction_id")}
    for rows in groups.values():
        for row in rows:
            ids["miss_id"].update(row.get("screening", []))
            for k in ids:
                if row.get(k) is not None:
                    ids[k].add(row[k])
    scoped = dict(
        conditions=cs,
        protocol=base["protocol"],
        windows=groups,
        records={
            k: {rid: base["records"][k][rid] for rid in sorted(used)}
            for k, used in ids.items()
        },
    )
    if spec.WEIGHTED.intersection(cs):
        scoped["weights"] = base["weights"]
    return scoped


def open_rows(source, seal_sha256, grant_sha256, binding, scopes, out):
    doc, data = verify(source, seal_sha256, grant_sha256, scopes=scopes, out=out)
    plan = {k: v for subset in scopes.values() for k, v in subset.items()}
    return doc, data, *join(doc, data, binding, plan)


def registered_binding(doc, binding):
    """仅在公开预测验封后，核对受控登记和全部任务对应的输入来源。"""
    d = windows.document(binding, doc["grant"]["binding_sha256"])
    ticket = doc["ticket"]
    need(d["ticket_sha256"] == doc["grant"]["ticket_sha256"], "Wrong binding")
    plan = cc.pieces(d["request"])
    b = d["base"]
    need(b["conditions"] == cc.conditions(plan), "Wrong requested conditions")
    extra = d["c14"]
    need(
        bool(extra) == any(v["condition"] == "C14" for v in plan.values()),
        "Unexpected C14 request",
    )
    groups = b["windows"] | extra.get("windows", {})
    need(fp(cc.jobs(plan, groups)) == fp(ticket["jobs"]), "Different windows or jobs")
    return plan, d


def keyed_labels(d, ticket):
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
    return labels


def join(doc, data, binding, selection=None):
    plan, d = registered_binding(doc, binding)
    b, extra = d["base"], d["c14"]
    groups = b["windows"] | extra.get("windows", {})
    samples = {doc["cases"][k]["input"]: ev.observable(v) for k, v in data.items()}
    for sid, pin in d["refs"].items():
        x = spec.arrays(binding.parent / (key(sid) + ".npz"), pin)
        need(spec.observable(x) == sid and sid not in samples, "Incorrect original")
        samples[sid] = x
    if selection is not None:
        need(selection.keys() <= plan.keys(), "Missing requested predictions")
        plan = selection
        b = project(b, plan)
        include_c14 = any(v["condition"] == "C14" for v in selection.values())
        if not include_c14:
            extra = {}
        groups = b["windows"] | extra.get("windows", {})
    if extra:
        recognition_c14.audit(samples, b, extra)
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
    if selection is None:
        need(fp(proof) == d["proof"], "Different audited population")
    labels = keyed_labels(d, doc["ticket"])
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


def decisions(d):
    return {
        tuple(index[1:]): bool(ok)
        for index, ok in zip(d["trace_sor_idx"], d["trace_sor_available"], strict=True)
    }


def status(d, available, index):
    if not d["trace_alarm"][index]:
        return "missed"
    if not available[index]:
        return "unavailable"
    return "accepted" if d["trace_sor_accepted"][index] else "rejected"


def residuals(binding, draw, originals, full):
    details = []
    for item, x, d in zip(
        binding["windows"][f"C7/{draw}"], originals, full, strict=True
    ):
        points = binding["records"]["direction_id"][item["direction_id"]]["points"]
        rows = []
        available = decisions(d)
        for p in points:
            m, j, t = p["point"]
            index = (t, m, j)
            delta = d["trace_xoff"][index] - x["xy"][index]
            rows.append(
                dict(
                    point=p["point"],
                    status=status(d, available, index),
                    alarm=bool(d["trace_alarm"][index]),
                    accepted=bool(d["trace_sor_accepted"][index]),
                    residual=float(np.linalg.norm(delta) / p["scale"]),
                )
            )
        details.append(rows)
    return details


def materialize(doc, data, plan, labels):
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

    return (
        dict(
            members=ids,
            roster=rc.roster(),
            assignment=assignment,
            classes=list(rc.CLASSES),
            records=pieces,
            metrics=metrics,
        ),
        values,
        predictions,
    )


def evaluate(doc, data, plan, d, labels, samples, replayed=False):
    from . import recognition_59b

    result, values, predictions = materialize(doc, data, plan, labels)
    metrics, assignment = result["metrics"], result["assignment"]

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
    cfg = rc.config()
    recognition_59b.evaluate(result, values, predictions, labels, d["base"], originals)
    if {"103", "105"}.intersection(d["request"]):
        from . import recognition_gaps

        result["gaps"] = recognition_gaps.evaluate(
            originals, assignment, values, paired, summarize, cfg
        )
    if {"107", "108", "109", "110"}.intersection(d["request"]):
        from . import recognition_62

        recognition_62.tabulate(
            doc, plan, result, values, predictions, labels, originals, replayed
        )
    return result


def replay(source, doc, receipt, digest, grant_sha256):
    from pathlib import Path

    if receipt is None:
        need(digest is None, "Unbound replay digest")
        return None
    execution.check(doc)
    run = windows.document(receipt, digest)
    need(run.get("execution_id") != doc["execution"]["id"], "Same prediction execution")
    need(isinstance(run.get("seal"), str), "Missing replay seal")
    target = Path(run["seal"])
    need(
        target.name == "seal.json"
        and target.resolve() == receipt.resolve().with_name("seal.json")
        and not target.is_symlink(),
        "Expected sibling replay seal",
    )
    check, _ = verify(target, run["seal_sha256"], grant_sha256)
    from .recognition_ablation import reconcile

    execution.check_receipt(check, run, grant_sha256)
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
    return publish(
        out, seal_sha256, grant_sha256, proof, plan, labels, results, replay_sha256
    )


def publish(
    out,
    seal_sha256,
    grant_sha256,
    proof,
    plan,
    labels,
    results,
    replay_sha256=None,
    extra=(),
):
    files = (
        *extra,
        "recognition_59b",
        "recognition_comparison",
        "recognition_paths",
        "recognition_gaps",
        "recognition_ablation",
        "recognition_62",
        "recognition_ofmr",
        "recognition_states",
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
