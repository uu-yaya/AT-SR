"""验封 RMFM 配对张量后回查 M-B 和 P0。复评分不做检测、恢复、构建或屏蔽。"""

from pathlib import Path
from uuid import uuid4
from mpgcn.dataset.atsr_feeders.volleyball import volleyball_graph

from utils.io import need, save, sha
from .. import rmfm_contract as contract
from ..inputs import rmfm_stage as preparation
from ..inputs.acceptance import compare
from ..ofmr_contract import members
from ..pad_contract import checked_ref, checked_json, arrays, arrays_id, attempt
from ..predict.handoff import only, _serial
from . import ofmr_review, rmfm, rmfm_counts
from .rmfm_counts import inspect, aggregate, summary


def load(run, m):
    state = contract.window(run.parents[1] / "public", m)
    path = run / (m["token"] + ".npz")
    with only(path):
        output = arrays(path, m["result"])
        need(
            output.keys() == {"pre", "post", "human", "converted"},
            "Invalid RMFM bundle",
        )
        compare("RMFM result", arrays_id(output), m["result_id"])
    return dict(state, **output)


def unseal(run, rec):
    """独立验封全部成员。在任何私有绑定读取前完成检查。"""
    base = run.parents[1]
    need(
        run.resolve() == run
        and run.parent == base / "runs"
        and base.parent.name == "Verify",
        "Wrong RMFM seal location",
    )
    digest = checked_ref(base / "seals" / (run.name + ".ref"))
    seal = checked_json(run / "predictions_frozen.json", digest)
    need(
        seal["entry"] == "atsr-predict"
        and seal["ok"] is True
        and seal["mode"] == "Verify"
        and seal["schema"] == contract.SCHEMA
        and seal["run"] == run.name,
        "Invalid RMFM seal",
    )
    ticket = base / "public" / seal["ticket"]
    need(ticket.parent == base / "public", "Unexpected RMFM ticket")
    doc, reg, prepared = contract.public(ticket)
    compare("prepared registration", seal["prepared_sha256"], prepared)
    compare("version", seal["version"], reg["version"])
    rows = checked_json(run / "predictions.json", seal["sha256"])
    wanted = list(members(doc))
    need(
        len(rows) == seal["actual"] == seal["expected"] == len(wanted),
        "Incomplete RMFM",
    )
    rec.update(
        seal=digest,
        run=str(run),
        ticket=ticket.name,
        prepared_sha256=prepared,
        version=reg["version"],
        expected=len(wanted),
        faults=[],
        inspection={},
    )
    for m, row in zip(wanted, rows, strict=True):
        t = m["token"]
        rec["current"] = t
        compare(
            "RMFM member",
            row,
            dict(m, result=row["result"], result_id=row["result_id"]),
        )
        d = load(run, row)
        audit = inspect(d)
        rec["inspection"][t] = audit
        if not audit["ok"]:
            rec["faults"].append(t)
    rec.pop("current")
    rec["actual"] = len(rows)
    return doc, reg, rows


def rebind(base, binding, doc, reg, rec):
    need(binding.absolute() == base / "private.json", "Wrong RMFM binding")
    private = checked_json(binding.absolute(), reg["private_sha256"])
    need(
        private["public"] == rec["ticket"]
        and private["entry"] == "atsr-inputs"
        and private["ok"] is True
        and private["mode"] == "Verify"
        and private["schema"] == contract.SCHEMA,
        "Wrong RMFM preparation",
    )
    record: dict = {}
    actual, selection = preparation.snapshot(
        Path(private["run"]),
        Path(private["binding"]),
        base / "public",
        record,
        issue=False,
    )
    compare(
        "recovery source",
        preparation.upstream(record),
        preparation.upstream(private["recovery"]),
    )
    compare("RMFM projection", actual, doc)
    rec.update(recovery=record, plan=record["plan"], batch=record["batch"])
    return selection


def pairs(rows):
    index = {(r["condition"], r["draw"], r["video"], r["anchor"]): r for r in rows}
    need(len(index) == len(rows), "Duplicate RMFM clip")
    checks = []
    for (c, d, v, a), x in index.items():
        if c != "C2" or ("C6", d, v, a) not in index:
            continue
        y = index["C6", d, v, a]
        for key in ("source_id", "seed", "miss_id", "observed"):
            compare("C2/C6 " + key, x[key], y[key])
        common = x["terminal"] == y["terminal"]
        if common:
            for k in ("remaining_bits", "dependent", "dependent_bits", "defined"):
                compare("C2/C6 " + k, x["audit"][k], y["audit"][k])
        checks.append(dict(C2=x["token"], C6=y["token"], shared_terminal=common))
    return checks


def score(run, binding, output_root=None, *, report=None):
    run = run.absolute()
    dest = (output_root or run.parents[1] / "scores") / uuid4().hex
    dest.mkdir(parents=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            schema=contract.SCHEMA,
            verifier=sha(__file__),
            rules=[sha(m.__file__) for m in (rmfm, rmfm_counts, ofmr_review)],
            scope="synthetic-Verify",
            formal=False,
        )
        if report is not None:
            rec.update(schema=report.SCHEMA, extra=report.versions())
        with _serial:
            doc, reg, rows = unseal(run, rec)
        selection = rebind(run.parents[1], binding, doc, reg, rec)
        index = {m["token"]: m for m in rows}
        detailed = []
        for m, z, methods, truth, _, _, _ in ofmr_review.members(
            rec["recovery"], selection
        ):
            t = m["token"]
            b = methods["M-B"]
            detailed.append(
                dict(
                    m,
                    features=index[t],
                    audit=rec["inspection"][t],
                    pad_skipped=bool(z["reject"]),
                    observed=arrays_id({"observed": z["observed"]}),
                    terminal=arrays_id(
                        dict(endpoints=b["endpoints"] >= 0, write=b["write"])
                    ),
                )
            )
            if report is not None and m["condition"] in report.CONDITIONS:
                with _serial:
                    data = load(run, index[t])
                detailed[-1].update(report.clip(m, z, truth, data))
        rec["members"] = detailed
        rec.pop("inspection")
        rec["pairs"] = pairs(detailed)
        graph = volleyball_graph()
        rec["layout"] = dict(
            shape=list(rmfm.SHAPE),
            streams=rmfm_counts.STREAMS,
            labels=list(rmfm_counts.LABELS),
            order="C",
            bits="base64 packbits little",
            center=list(map(int, graph.center)),
            parent=list(map(int, graph.connect_joint)),
            units={k: "rad" if k == "B_angle" else "px" for k in rmfm_counts.LABELS},
            trace="utils.experiment.scoring.rmfm.trace(stream,channel,t,node)",
        )
        rounds = []
        for g in selection[3]:
            clips = [m for m in detailed if m["group"] == g["group"]]
            faults = [m["token"] for m in clips if not m["audit"]["ok"]]
            audits = [m["audit"] for m in clips]
            rounds.append(
                dict(
                    g,
                    clips=len(clips),
                    groups=aggregate(audits),
                    table57=rmfm_counts.table57(audits),
                    faults=faults,
                    ok=not faults,
                )
            )
        rec["table57"] = rmfm_counts.table57([r["audit"] for r in detailed])
        rec["rounds"] = rounds
        rec["D13b"] = {}
        for condition in sorted({g["condition"] for g in rounds}):
            subset = [r for r in rounds if r["condition"] == condition]
            rec["D13b"][condition] = (
                summary(subset) if all(r["ok"] for r in subset) else dict(blocked=True)
            )
        if report is not None:
            report.summarize(rec)
        need(not rec["faults"], "Table 57 or feature validity failure")
        rec.update(ok=True)
        save(dest / "verification.json", rec)
    return dest / "verification.json"
