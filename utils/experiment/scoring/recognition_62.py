"""表 62 按表 61 的次序投影。按行选择时仍核对全体成员和三轮记录。"""

from utils.io import need
from .. import recognition_contract as rc, recognition_evidence as ev
from ..inputs.build import fingerprint as fp
from . import recognition_ablation as ab, recognition_comparison as cmp


def groups(row):
    names = [f"{c}/{m}" for m, cs in rc.config()["table61"].items() for c in cs]
    selected = names if row is None else row
    need(
        selected
        and len(set(selected)) == len(selected)
        and set(selected) <= set(names),
        "Invalid table 62 selection",
    )
    return {k: rc.expand(["62/" + k]) for k in names if k in selected}


def references(doc, names):
    refs = {}
    cached = set(doc["reused"])
    for name in names:
        job = doc["ticket"]["jobs"][fp(name)]
        ids = ev.task_ids(job)
        refs[name] = dict(
            job=fp(name),
            source=job["source"],
            templates=ids,
            reused=[i for i, k in enumerate(ids) if k in cached],
            calls=[doc["cases"][k]["call"] for k in ids],
        )
    return dict(
        model=doc["before"],
        ticket_sha256=doc["grant"]["ticket_sha256"],
        members_sha256=fp(doc["ticket"]["members"]),
        previous=doc["previous"],
        pieces=refs,
    )


def tabulate(doc, plan, result, values, predictions, labels, originals, replayed):
    expected = [k for k, subset in groups(None).items() if subset.keys() <= plan.keys()]
    names = rc.expand(["62/" + k for k in expected])
    need(
        {k for k in plan if plan[k]["method"].startswith("w/o ")}
        == {k for k in names if names[k]["method"] != rc.FULL},
        "Incomplete ablation pairs",
    )
    table = ab.evaluate(
        rc.config(),
        values,
        result["assignment"],
        predictions,
        labels,
        originals,
        replayed,
    )
    need(
        [r["condition"] + "/" + r["module"] for r in table] == expected,
        "Incomplete table 62",
    )
    result["table62"] = table
    result["table62_sources"] = references(doc, names)


def score(
    source,
    *,
    seal_sha256,
    grant_sha256,
    binding,
    out,
    row=None,
    replay_receipt=None,
    replay_sha256=None,
):
    scopes = groups(row)
    doc, data = cmp.verify(source, seal_sha256, grant_sha256, scopes=scopes, out=out)
    replayed = cmp.replay(source, doc, replay_receipt, replay_sha256, grant_sha256)
    selection = {k: v for subset in scopes.values() for k, v in subset.items()}
    plan, d, labels, proof, samples = cmp.join(doc, data, binding, selection)
    result, values, predictions = cmp.materialize(doc, data, plan, labels)
    originals = [samples[r["sample"]] for r in d["base"]["windows"]["C0"]]
    tabulate(doc, plan, result, values, predictions, labels, originals, replayed)
    return cmp.publish(
        out, seal_sha256, grant_sha256, proof, plan, labels, result, replay_sha256
    )
