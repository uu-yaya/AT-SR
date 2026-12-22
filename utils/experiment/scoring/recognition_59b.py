"""表 59(b) 的逐轮计数与配对引用。独立复评按行取完整轮次。"""

from collections import defaultdict

from utils.io import need
from .. import recognition_contract as rc, recognition_comparison as cc
from ..inputs.build import fingerprint as fp
from . import recognition_59a as base


def groups():
    names = {f"{c}/{m}": f"59b/{c}/{m}" for c, m in rc.config()["table59b"]}
    names.update({f"C0/{m}-vs-clean": f"C0/{m}" for m in (cc.CONTROLS[0], rc.FULL)})
    names.update({f"{c}/mask-vs-raw": f"{c}/Mask-Only" for c in ("C1", "C2")})
    return {k: rc.expand([v]) for k, v in names.items()}


def round_pair(a, b, draw, labels, left, right, members, keys):
    n = len(labels)
    need(
        n
        == len(left)
        == len(right)
        == len(set(members))
        == len(members)
        == len(keys)
        == len({tuple(k) for k in keys}),
        "Incomplete or duplicate paired members",
    )
    counts = base.compare(left, right, labels)
    lhs, rhs = (base.measures(labels, p) for p in (left, right))
    by_video: dict = defaultdict(list)
    for i, (_, v, _) in enumerate(keys):
        by_video[v].append(i)
    videos = []
    for v, idx in sorted(by_video.items()):
        x, y = (sum(int(p[i] == labels[i]) for i in idx) for p in (left, right))
        videos.append(dict(video=v, n=len(idx), left=x, right=y, net=y - x))
    need(
        all(
            sum(row[k] for row in videos) == counts[k]
            for k in ("left", "right", "net", "n")
        )
        and counts["net"] == counts["pf"] - counts["nf"]
        and counts["changed"] == counts["pf"] + counts["nf"] + counts["wrong_to_wrong"],
        "Different paired counts",
    )
    return dict(
        a=a,
        b=b,
        draw=draw,
        **counts,
        a_mca=lhs["mca"],
        b_mca=rhs["mca"],
        videos=videos,
        mpca_pp=100 * (rhs["mpca"] - lhs["mpca"])
        if lhs["mpca"] is not None and rhs["mpca"] is not None
        else None,
    )


def summary(rows):
    need(rows and len({r["draw"] for r in rows}) == len(rows), "Invalid paired draws")
    return dict(
        rounds=rows,
        **{
            k: base.aggregate([r[k] for r in rows])
            for k in ("a_mca", "b_mca", "pp", "mpca_pp")
        },
    )


def evaluate(result, values, predictions, labels, binding, originals, selected=None):
    from .recognition_comparison import cost, residuals
    from ..recognition_evidence import same

    cfg = rc.config()
    members, keys = result["members"], result["roster"]

    def pair(a, b, draw):
        return round_pair(
            a, b, draw, labels, predictions[a], predictions[b], members, keys
        )

    table = []
    auxiliary = {}
    for c, m in cfg["table59b"]:
        if selected is not None and f"{c}/{m}" not in selected:
            continue
        if rc.name(m, c, None if c == "C0" else 1) not in values:
            continue
        rows = []
        for draw in [None] if c == "C0" else cfg["draws"]:
            a, b = rc.name(m, c, draw), rc.name(rc.FULL, c, draw)
            if m in cc.CONTROLS:
                for r, f in zip(values[a], values[b], strict=True):
                    for field, v in r.items():
                        if field.startswith("pad_"):
                            same(field, v, f["trace_" + field])
            item = pair(a, b, draw)
            if c == "C7":
                item["offsets"] = residuals(binding, draw, originals, values[b])
            if c in ("C5", "C6"):
                item["references"] = [
                    dict(
                        index=i,
                        token=token,
                        key=keys[i],
                        a_case=x["case"],
                        b_case=y["case"],
                        a_correct=x["correct"],
                        b_correct=y["correct"],
                    )
                    for i, (token, x, y) in enumerate(
                        zip(
                            members,
                            result["records"][a],
                            result["records"][b],
                            strict=True,
                        )
                    )
                ]
                item["references_sha256"] = fp([a, b, draw, item["references"]])
            rows.append(item)
        table.append(dict(condition=c, method=m, **summary(rows)))
    clean = rc.name(rc.CLEAN, "C0", None)
    for m in (cc.CONTROLS[0], rc.FULL):
        name = rc.name(m, "C0", None)
        k = f"C0/{m}-vs-clean"
        if (selected is None or k in selected) and clean in values and name in values:
            row = pair(clean, name, None)
            auxiliary[k] = summary([row])
            result.setdefault("c0", {})[m] = dict(
                **cost(values[name], result["assignment"]), pair=row
            )
    for c in ("C1", "C2"):
        k = f"{c}/mask-vs-raw"
        if (
            (selected is None or k in selected)
            and rc.name("Mask-Only", c, 1) in values
            and rc.name(rc.RAW, c, 1) in values
        ):
            auxiliary[k] = summary(
                [
                    pair(rc.name(rc.RAW, c, d), rc.name("Mask-Only", c, d), d)
                    for d in cfg["draws"]
                ]
            )
    if selected is not None:
        need(
            set(selected)
            == set(auxiliary) | {r["condition"] + "/" + r["method"] for r in table},
            "Missing rows",
        )
    result.update(table59b=table, auxiliary=auxiliary)


def score(source, *, seal_sha256, grant_sha256, binding, out, row=None):
    from . import recognition_comparison as cmp

    catalog = groups()
    selected = list(catalog) if row is None else row
    need(
        selected
        and len(set(selected)) == len(selected)
        and set(selected) <= catalog.keys(),
        "Invalid comparison row",
    )
    scope = {k: catalog[k] for k in selected}
    doc, data, plan, d, labels, proof, samples = cmp.open_rows(
        source, seal_sha256, grant_sha256, binding, scope, out
    )
    result, values, predictions = cmp.materialize(doc, data, plan, labels)
    originals = [samples[r["sample"]] for r in d["base"]["windows"]["C0"]]
    evaluate(result, values, predictions, labels, d["base"], originals, selected)
    return cmp.publish(out, seal_sha256, grant_sha256, proof, plan, labels, result)
