"""P3–P6 实际合成表行、点位、案例和作用范围。这里不执行预测或改变写回。"""

from collections import Counter
from math import ceil, floor, isfinite, log2

import numpy as np

from utils.io import need
from .preflight import digest
from .scoring.sor_quality import category
from .preflight_presentation_local import nearest
from .preflight_scoring_tables import CLEAN, RAW, FULL, name

CODES = {"corrected": ["101", "001"], "still_wrong": ["100", "000"]}


def _locator(p, rows):
    # D5、D6 点例按 token + 原槽位/帧/关节定位，不以数组行序代替原槽位。
    rec, row, truth = rows[p["token"]]
    v, a, slot, j, t = p["key"]
    z = rec["B"]
    pos = int(np.flatnonzero(z["persons"] == slot)[0])
    loc = t, pos, j
    need(
        (v, a) == (row["video"], row["anchor"]) and truth["offset"][loc],
        "Example outside source offsets",
    )
    return dict(
        frame=int(z["source_frames"][t]),
        position=[pos, j, t],
        original=truth["reference"][loc].tolist(),
        raw=z["raw"][loc].tolist(),
        temporary=z["temporary"][loc].tolist(),
    )


def _examples(figure, density, roster, sor):
    rows = {
        rec["token"]: (rec, row, t)
        for group in roster.values()
        for rec, row, t in group
    }
    sealed = {row["token"]: row for g in sor["groups"] for row in g["rows"]}
    cases = []
    for item in figure:
        p = item["case"]
        out = {k: item[k] for k in ("condition", "group", "status", "case", "counts")}
        if p is not None:
            point = _locator(p, rows)
            candidates = {}
            for method, d in sealed[p["token"]]["direct"].items():
                i = p["alarm_index"]
                slot, j, t = point["position"]
                need(d["idx"][i].tolist() == [0, t, slot, j], "Wrong D5 coordinate")
                candidates[method] = dict(
                    ref_frames=d["ref_frames"][i].tolist(),
                    source=int(d["source"][i]),
                    candidate=d["candidate_xy"][i].tolist()
                    if d["available"][i]
                    else None,
                )
            point.update(candidates=candidates)
            out.update(point=point)
        cases.append(out)
    linked = {}
    for label, sample in density["cases"].items():
        if sample is None:
            linked[label] = dict(reason="no_eligible_category")
            continue
        point = _locator(sample, rows)
        d = sealed[sample["token"]]["writeback"]
        i = sample["alarm_index"]
        pos, j, t = point["position"]
        need(
            d["idx"][i].tolist() == [0, t, pos, j]
            and d["available"][i]
            and d["has_evidence"][i]
            and bool(d["decision"][i]) == (sample["ext"] > density["threshold"]),
            "Wrong D6 evidence",
        )
        linked[label] = dict(
            point,
            candidate=d["candidate_xy"][i].tolist(),
            accepted=bool(d["decision"][i]),
        )
    return cases, linked


def _density(density, rounds):
    # 与 P7 presentation_ranking 的零点网格一致。仅从已验封样本派生，不加载归档器。
    def edges(values, unit, target):
        lo, hi = min(0, min(values)), max(unit, max(values))
        step = unit * 2 ** max(0, ceil(log2((hi - lo) / (target * unit))))
        return [step * i for i in range(floor(lo / step) - 1, ceil(hi / step) + 2)]

    priority = ("C5", "C3", "C4", "C6", "C7")
    counts = {(r["condition"], r["draw"]): r["common"] for r in rounds}
    need(
        len(counts) == len(rounds) == 15
        and set(counts) == {(c, d) for c in priority for d in (1, 2, 3)},
        "Incomplete D6 density population",
    )
    which = next((c for c in priority if sum(counts[c, d] for d in (1, 2, 3))), None)
    points = density["samples"]
    if which is None:
        need(
            not points and not any(density["cases"].values()),
            "Unexpected empty D6 case",
        )
        return dict(reason="no_common_candidates", condition=None, count=0)
    need(
        which == density["condition"]
        and all(p["condition"] == which for p in points)
        and Counter(p["draw"] for p in points)
        == Counter({d: counts[which, d] for d in (1, 2, 3)}),
        "Different D6 source",
    )
    x = [p["ext"] for p in points]
    y = [p["gain"] for p in points]
    gate = density["threshold"]
    xe = edges([gate, *x], 0.25, 44)
    ye = edges([*density["lines"], *y], 0.125, 26)
    bins = np.histogram2d(x, y, [xe, ye])[0].astype(int)
    need(int(bins.sum()) == len(points), "Lost D6 samples")
    return dict(
        condition=which,
        count=len(points),
        x_edges=xe,
        y_edges=ye,
        counts=bins.tolist(),
        mode="points" if len(set(x)) == 1 or len(set(y)) == 1 else "bins",
        accepted=sum(a > gate for a in x),
        rejected=sum(a <= gate for a in x),
        per_class=dict(Counter(category(y0) for y0 in y)),
    )


def repair_tables(test, validation, roster, sor):
    t = test["tables"]
    direct = t["2.1"]["figure_D5"]
    ranking = t["2.2A"]
    coverage = t["2.2B"]
    sweep = validation["tables"]["2.3A2"]
    b, c = t["2.3B"], t["2.3C"]
    examples, points = _examples(direct, ranking["density"], roster, sor)
    need(
        sweep["D7_1"] == sweep["figure_D7"]["curve"] + [sweep["figure_D7"]["separate"]],
        "Different D7 levels",
    )
    return {
        "interpolation-errors": dict(
            figure=direct,
            rounds=[r for r in t["2.1"]["rounds"] if r["condition"] in ("C5", "C6")],
        ),
        "interpolation-examples": dict(examples=examples),
        "candidate-evidence": dict(
            a=ranking["figure_D6a"],
            D7=ranking["D7"],
            b=coverage["figure_D6b"],
            D8=coverage["D8"],
        ),
        "candidate-density": dict(
            density=ranking["density"],
            view=_density(ranking["density"], ranking["rounds"]),
            evidence=points,
            population=[
                {k: r[k] for k in ("condition", "draw", "common", "no_evidence")}
                for r in ranking["rounds"]
            ],
        ),
        "added-evidence": dict(D8=coverage["D8"], rounds=coverage["rounds"]),
        "no-evidence": t["2.3A1"],
        "gate-sweep": dict(figure=sweep["figure_D7"], rounds=sweep["rounds"]),
        "gate-thresholds": dict(levels=sweep["D7_1"], rounds=sweep["rounds"]),
        "writeback-effect": dict(D10a=b["D10a"], rounds=b["rounds"]),
        "offset-states": dict(
            figure=b["figure_D7_1"],
            states=b["state_order"],
            rounds=[r for r in b["rounds"] if r["condition"] in ("C5", "C6")],
        ),
        "selection-quality": dict(
            figure=c["figure_D7_2"], D10e=c["D10e"], H7b=c["H7b"]
        ),
        "equal-budget": dict(D10c=c["D10c"], rounds=c["rounds"]),
    }


def feature_tables(report, overlap):
    def rounds(field):
        return [
            dict(
                condition=r["condition"],
                draw=r["draw"],
                tokens=r["tokens"],
                counts=r[field],
            )
            for r in report["rounds"]
            if field in r
        ]

    return {
        "fill-overall": dict(D11=report["D11"], rounds=rounds("D11")),
        "fill-modified": dict(rounds=rounds("D11"), point_links=digest(overlap["18"])),
        "offset-endpoints": dict(rounds=rounds("D12")),
        "remaining-points": dict(rounds=rounds("D13a")),
        "dependent-components": dict(rounds=rounds("groups")),
        "residual-error": dict(
            D14=report["D14"],
            notes=report["D14_notes"],
            rounds=[r for r in rounds("groups") if r["condition"] != "C0"],
            point_links={
                # 图 18 只有 C6 与 D14 相交，C5 不产生 D14 分母。
                "18": digest(
                    [
                        {"token": r["token"], "d14": r["d14"]}
                        for r in overlap["18"]["members"]
                        if r["condition"] == "C6"
                    ]
                ),
                **{k: digest(overlap[k]) for k in ("19a", "19b")},
            },
        ),
        "missing-examples": {k: overlap[k] for k in ("19a", "19b")},
    }


def select_repairs(association, populations, roster):
    """P7 图 20。先核全部六轮，再按同一条件优先、首个合格轮和带符号中位数选取。"""
    order = [(c, d) for c in ("C5", "C6") for d in (1, 2, 3)]
    verified = []
    first = {c: {} for c in ("C5", "C6")}
    for (c, d), row, pool in zip(order, association, populations, strict=True):
        need(
            (row["condition"], row["draw"])
            == (pool["condition"], pool["draw"])
            == (c, d)
            and len(row["codes"]) == len(roster),
            "Missing, wrong or reordered figure 20 population",
        )
        cases = row["cases"]
        need(
            0 < len(cases) == len(association[0]["cases"]) <= len(roster)
            and all(k["index"] == i for i, k in enumerate(cases)),
            "Missing figure 20 measured case",
        )
        for key, codes in CODES.items():
            indices = [i for i, code in enumerate(row["codes"]) if code in codes]
            valid = [
                i
                for i in indices
                if i < len(cases) and cases[i]["nme_off"]["delta"] is not None
            ]
            need(
                all(isfinite(cases[i]["nme_off"]["delta"]) for i in valid),
                "Nonfinite figure 20 error",
            )
            selected = [i for i in valid if cases[i]["nme_off"]["delta"] < 0]
            expected = dict(
                indices=indices,
                evaluable_indices=valid,
                selected_indices=selected,
                total=len(indices),
                evaluable=len(valid),
                lower=len(selected),
            )
            need(expected == pool[key], "Different figure 20 eligible population")
            if selected:
                first[c].setdefault(key, (row, selected))
        verified.append(pool)
    shared = next((c for c, v in first.items() if v.keys() == CODES.keys()), None)
    chosen = {}
    for key in CODES:
        condition = shared or next((c for c, v in first.items() if key in v), None)
        if condition is None:
            chosen[key] = dict(selected=None, reason="no_eligible_clip")
            continue
        row, ids = first[condition][key]
        i = nearest(
            ids, lambda i: row["cases"][i]["nme_off"]["delta"], lambda i: roster[i]
        )
        item = row["cases"][i]
        info = item["nme_off"]
        points = info["points"]
        local = [
            j
            for j, p in enumerate(points)
            if p["status"] == "accepted"
            and p["displacement_px"] > 1e-6
            and p["gain"] is not None
            and p["gain"] > 1e-6
        ]
        need(local == info["local_indices"], "Wrong local beneficial point")
        j = (
            nearest(local, lambda j: points[j]["gain"], lambda j: points[j]["point"])
            if local
            else None
        )
        chosen[key] = dict(
            selected=i,
            member=item["member"],
            token=item["token"],
            condition=condition,
            draw=row["draw"],
            code=row["codes"][i],
            delta=info["delta"],
            point=points[j] if j is not None else None,
            reason=None if local else "no_beneficial_changed_accepted_point",
        )
    return dict(shared_condition=shared, chosen=chosen, populations=verified)


def recognition_tables(doc, r, overlap):
    a, b = r["table59a"], r["table59b"]
    modules = r["table62"]
    intervals = r["intervals"]
    sampling = digest(r["sampling"]["indices"].tolist())
    need(len(intervals) == 12 and len(r["table60"]) == 24, "Incomplete F11 sources")
    for item in (*b, *modules):
        if "comparison" in item:
            cmp = intervals[item["comparison"]]
            need(
                all(cmp[k] == item[k] for k in ("condition", "method")),
                "Misaligned interval",
            )
    scope = [
        dict(
            condition=item["condition"],
            module=item["module"],
            rounds=[
                {
                    k: t[k]
                    for k in ("a", "b", "draw", "counts", "indices", "denominators")
                }
                for t in item["rounds"]
            ],
        )
        for item in modules
    ]
    outcomes = select_repairs(r["association"], r["figure20"], r["roster"])
    for choice in outcomes["chosen"].values():
        if choice["selected"] is not None:
            c, d, i = choice["condition"], choice["draw"], choice["selected"]
            need(r["members"][i] == choice["member"], "Misaligned figure 20 member")
            choice["scores"] = {
                p: doc["pieces"][p]["scores"][i].tolist()
                for p in (CLEAN, name(RAW, c, d), name(FULL, c, d))
            }
    return {
        "recognition-main": dict(table59a=a, sampling_compare=r["sampling_compare"]),
        "recognition-controls": dict(
            table59b=b,
            auxiliary=r["auxiliary"],
            intervals=intervals[:4],
            index=sampling,
        ),
        "recognition-ablation": dict(
            table61=r["table61"],
            table62=modules,
            intervals=intervals[4:],
            index=sampling,
        ),
        "module-scope": dict(rows=scope),
        "confusion-c5": r["figure17"],
        "prediction-states": dict(table60=r["table60"]),
        "endpoint-predictions": dict(geometry=overlap["18"], four_cells=r["figure18b"]),
        "repair-predictions": outcomes,
    }


def check_references(scope, r):
    """从已复核的逐轮方法字段交叉核对计划，而非只比预期份数。"""

    def lookup(rows, fields):
        return {t[k] for row in rows for t in row["rounds"] for k in fields}

    modules = lookup(r["table62"], ("a", "b"))
    sources = {
        "recognition-main": lookup(r["table59a"], ("clean", "raw", "full")),
        "prediction-states": {
            v[k] for v in r["table60"] for k in ("clean", "raw", "full")
        },
        "recognition-controls": lookup(r["table59b"] + r["auxiliary"], ("a", "b")),
        "recognition-ablation": modules,
        "module-scope": modules,
        "confusion-c5": {
            key for panel in r["figure17"].values() for key in panel["keys"]
        },
        "repair-predictions": {key for a in r["association"] for key in a["states"]},
    }
    sources["endpoint-predictions"] = sources["repair-predictions"] | lookup(
        [row for row in r["table62"] if row["module"] == "OFMR"], ("a", "b")
    )
    sources["missing-examples"] = (
        {CLEAN}
        | lookup([row for row in r["table62"] if row["module"] == "RMFM"], ("a", "b"))
        | lookup(
            [row for row in r["table59b"] + r["auxiliary"] if row["condition"] == "C2"],
            ("a", "b"),
        )
    )
    for uid, keys in sources.items():
        need(
            sorted(keys) == scope[uid]["pieces"],
            f"Different recognition references for {uid}",
        )
