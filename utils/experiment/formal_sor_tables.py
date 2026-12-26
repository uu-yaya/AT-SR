"""实验 2.1–2.3。仅对既有验封记录逐条件、逐轮评分，轮内累计后再等权汇总。"""

from collections import defaultdict
from fractions import Fraction
import math

import numpy as np
from utils.io import need, now, save, sha
from . import formal_sor as stage
from .formal_sor_score import joined
from .pad_contract import checked_json
from .preflight_sor_score import _ranking
from .predict.sor_candidates import DirectOffsets
from .scoring import (
    sor_gates as gates,
    sor_writeback as write,
    sor_ranking as ranking,
    sor_offsets as direct,
)
from .scoring import sor_selection as selection
from .scoring.sor_expectation import numeric
from .scoring.sor_offsets import stats, direction

FREEZE = "922c1c7e146bafc41f81971c21f37d0d47e60fdfb276a4b624980671a4009eab"
PLAN = "c4905707a4ddf7cc353e023361c8fabea520b293cd8985e2b0d00160df99bea3"


def matched(w, z, truth, b, t):
    """复用已核的完整方案逐位置误差；各方式的写回、实际修改和证据分别按报警行对齐。"""
    loc = tuple(b["idx"][:, 1:].T)
    valid = b["available"]
    untouched = truth["reference_observed"] & ~truth["offset"] & ~truth["missing"]
    need(
        ((untouched[loc] ^ truth["offset"][loc])[valid]).all(),
        "Unknown candidate population",
    )
    for v in (t, b):
        need(
            np.array_equal(v["changed"][loc], b["all_changed"][loc] & v["decision"])
            and np.array_equal(
                v["after_offsets"][loc],
                np.where(v["decision"][:, None], b["candidate_xy"], z["raw"][loc]),
            ),
            "Decision mismatch",
        )
    pts = [
        dict(
            alarm_index=i,
            untouched=bool(u),
            evidence=bool(e),
            modified=bool(m),
            full=bool(a),
            topk=bool(p),
        )
        for i, (u, e, m, a, p) in enumerate(
            zip(
                untouched[loc],
                b["has_evidence"],
                b["all_changed"][loc],
                b["decision"],
                t["decision"],
                strict=True,
            )
        )
        if valid[i]
    ]
    return dict(
        {
            k: w[k]
            for k in ("token", "position", "group", "condition", "draw", "untouched")
        },
        candidates=pts,
        offsets=w["points"],
    )


def point_record(info, z, truth, w, b, t):
    """每条记录以实际窗口帧、原始槽位、关节定位，保留全部人工偏移的误差分解。"""
    pts = w["points"]
    off = truth["offset"]
    coordinates = np.argwhere(off)
    loc = tuple(b["idx"][:, 1:].T)
    candidate = b["available"] & truth["offset"][loc] & b["has_evidence"]
    ids = np.flatnonzero(candidate)
    by_row = {v["alarm_index"]: v for v in pts if v["alarm_index"] is not None}
    d = dict(
        token=info["token"],
        video=info["video"],
        anchor=info["anchor"],
        positions=coordinates,
        alarm_index=np.array(
            [p["alarm_index"] if p["alarm_index"] is not None else -1 for p in pts],
            np.int32,
        ),
        input_error=np.array([p["input_error"] for p in pts]),
        all_error=np.array([p["all_error"] for p in pts]),
        full_error=np.array([p["full_error"] for p in pts]),
        state=np.array([write.STATES.index(p["state"]) for p in pts], np.uint8),
        no_evidence_direct=np.array([p["no_evidence_direct"] for p in pts], bool),
        common_rows=ids,
        common_positions=b["idx"][ids, 1:],
        gain=np.array([by_row[i]["gain"] for i in ids]),
        pad=b["score"][ids],
        ext=b["ext"][ids],
        abs=b["abs"][ids],
        scg=b["decision"][ids],
        topk=t["decision"][ids],
        rank=t["rank"][ids],
    )
    for name in write.METHODS:
        changes = w["methods"][name]["positions"]
        d[name + "_modified_index"] = np.asarray(
            [p["alarm_index"] for p in changes], np.int32
        )
        d[name + "_distance"] = np.asarray([p["distance"] for p in changes], np.float64)
    return d


def round_data(root, bundle, dest, controls):
    folder, seal, seed = bundle
    meta = seal["meta"]
    c, d = meta["condition"], meta["draw"]
    key = stage.pairs.version_key(c, d)
    clips, quality, all_writes, matched_clips = [], [], [], []
    writer = stage.Writer(dest / (key + ".bin"))
    for info, z, truth, scales, row in joined(root, *bundle):
        b = row["writeback"]
        top = row["topk"]
        full = write.full_result(b)
        w = write.clip(info, z, truth, scales, b)
        all_writes.append(w)
        matched_clips.append(matched(w, z, truth, b, top))
        if c != "C0":
            quality.append(_ranking(info, z, truth, scales, b))
        if "direct" in row:
            outputs = {
                m: DirectOffsets(
                    r,
                    *(
                        r[k]
                        for k in (
                            "after_offsets",
                            "observed",
                            "occupied",
                            "accepted",
                            "changed",
                        )
                    ),
                )
                for m, r in row["direct"].items()
            }
            clips.append(direct.clip(info, z, truth, outputs))
        if "limb" in row:
            evidence = gates._evidence(full)
            for name in ("limb", "retain"):
                other = evidence | row[name]
                claim = gates.clip(info, z, truth, scales, {name: other, "full": full})
                need(claim["full_id"] == w["full_id"], "Disagreeing SCG controls")
                controls[name].append(claim)
        writer.add(point_record(info, z, truth, w, b, top))
    details = writer.seal()
    group = dict(
        group=seal["group"],
        condition=c,
        draw=d,
        seed=seed,
        members=meta["members"],
        **seal["budget"],
    )
    observed = write.round_result(all_writes)
    equal = selection.round_result(group, matched_clips)
    need(
        observed["N"] == equal["N"]
        and observed["K"] == equal["K"]
        and observed["M"] == equal["M"]
        and observed["full"]["error_sum"] == equal["methods"]["full"]["error_sum"]
        and observed["full"]["modified"]
        == equal["methods"]["full"]["untouched_modified"],
        "Equal-budget baseline differs",
    )
    result = {"2.3B": observed, "2.3C": equal}
    if clips:
        summary = direct.summary(clips)
        r = summary["rounds"][0]
        need(
            r["D6"]["O-FB"]["nmeoff"]["value"] == observed["all"]["nmeoff"]
            and r["D6"]["O-FB"]["umr"]["numerator"] == observed["all"]["modified"],
            "G0 and O-FB do not agree",
        )
        result["2.1"] = dict(
            r, case=summary["figure_D5"][0]["case"] if summary["figure_D5"] else None
        )
    if quality:
        r = ranking._round(quality)
        need(
            r["beneficial"] == equal["B"]
            and r["harmful"] == equal["H"]
            and r["neutral"] == equal["neutral"],
            "Unexpected finite quality mismatch",
        )
        points = [p for clip in quality for p in clip["points"]]
        result["2.2A"] = dict(
            r,
            seed=seed,
            cases={k: ranking._case(points, k) for k in ("beneficial", "harmful")},
        )
    save(dest / (key + ".json"), numeric(result))
    return result, dict(**details, summary=sha(dest / (key + ".json")))


def conditions(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"]].append(r)
    return {c: sorted(groups[c], key=lambda r: r["draw"] or 0) for c in sorted(groups)}


def summarize_direct(rows):
    tables, fig, h = {}, [], []
    for c, sub in conditions(rows).items():
        entry = dict(
            D6={
                name: dict(
                    nmeoff=stats(sub, lambda r: r["D6"][name]["nmeoff"]["value"]),
                    umr_percent=stats(sub, lambda r: r["D6"][name]["umr"]["percent"]),
                )
                for name in ("O0", "O2", "O-FB")
            }
        )

        def panel(get):
            return {k: stats(sub, lambda r: get(r)[k]) for k in ("A", "B", "delta")}

        a = panel(lambda r: r["D5a"]["endpoint"])
        b = panel(lambda r: r["D5b"])
        entry.update(
            D5a=dict(
                all=panel(lambda r: r["D5a"]["all"]),
                endpoint=a,
                endpoint_percent=stats(sub, lambda r: r["D5a"]["endpoint_percent"]),
            ),
            D5b=b,
            fallback_percent=stats(sub, lambda r: r["D5b"]["percent"]),
            overall_delta=stats(sub, lambda r: r["overall_delta"]),
        )
        tables[c] = entry
        h.append(
            dict(
                condition=c,
                H5a=direction(sub, lambda r: r["D5a"]["endpoint"]["delta"]),
                H5b=direction(sub, lambda r: r["D5b"]["delta"]),
            )
        )
        if c in ("C5", "C6"):
            selected = next((r["case"] for r in sub if r["case"] is not None), None)
            fig.append(
                dict(
                    condition=c,
                    a=a,
                    b=b,
                    case=selected,
                    counts=[
                        dict(
                            draw=r["draw"],
                            a=r["D5a"]["endpoint"]["n"],
                            a_percent=r["D5a"]["endpoint_percent"],
                            b=r["D5b"]["n"],
                            b_percent=r["D5b"]["percent"],
                        )
                        for r in sub
                    ],
                )
            )
    return dict(rounds=rows, conditions=tables, figure_D5=fig, hypotheses=h)


def summarize_ranking(rows, plan):
    table = []
    groups = conditions(rows)
    for c, sub in groups.items():
        valid = [r for r in sub if r["delta"] is not None]
        half = direction(valid, lambda r: r["ext"] - Fraction(1, 2))
        delta = direction(valid, lambda r: r["delta"])
        h = dict(
            n=len(valid),
            ext_above_half=half,
            delta=delta,
            both=sum(r["ext"] > Fraction(1, 2) and r["delta"] > 0 for r in valid),
            both_means_positive=(half["mean"] > 0 and delta["mean"] > 0)
            if valid
            else None,
        )
        table.append(
            dict(
                condition=c,
                H6a=h,
                **{k: sum(r[k] for r in sub) for k in ranking.COUNTS},
                **{k: stats(sub, lambda r: r[k]) for k in (*ranking.SCORES, "delta")},
            )
        )
    preferred = next(
        (c for c in plan["D6"]["priority"] if any(r["common"] for r in groups[c])), None
    )
    sub = groups.get(preferred, [])
    cases = {
        k: next((r["cases"][k] for r in sub if r["cases"][k]), None)
        for k in plan["D6"]["cases"]
    }
    density = dict(
        condition=preferred,
        x="ext",
        y="gain",
        lines=[-1e-6, 0, 1e-6],
        threshold=plan["delta"],
        cases=cases,
        no_evidence=sum(r["no_evidence"] for r in sub),
        samples=sum(r["common"] for r in sub),
        files=[
            stage.pairs.version_key(r["condition"], r["draw"]) + ".bin" for r in sub
        ],
    )
    return dict(
        rounds=rows,
        D7=table,
        figure_D6a=dict(chance=0.5, points=table),
        density=density,
    )


def summarize_writes(rows):
    a, b, fig, h = {}, {}, {}, {}
    for c, sub in conditions(rows).items():
        methods = a[c] = dict(input=stats(sub, lambda r: r["input"]))
        for name in write.METHODS:
            ids = sorted({i for r in sub for i in r[name]["clips"]})
            methods[name] = dict(
                modified_point_occurrences=sum(r[name]["modified"] for r in sub),
                modified_clip_occurrences=sum(r[name]["modified_clips"] for r in sub),
                distinct_clips=len(ids),
                clips=ids,
                **{
                    k: stats(sub, lambda r: r[name][k])
                    for k in (
                        "umr",
                        "nmeoff",
                        "p50",
                        "p95",
                        "modified",
                        "modified_clips",
                        "accepted",
                    )
                },
            )
        b[c] = {k: direction(sub, lambda r: r["delta"][k]) for k in sub[0]["delta"]}
        h[c] = write.joint(sub)
        if c != "C0":
            fig[c] = {
                s: {
                    k: stats(sub, lambda r: r["states"][s][k])
                    for k in ("point_percent", "residual_percent", "contribution")
                }
                for s in write.STATES
            }
    return dict(
        rounds=rows,
        D10a=a,
        D10b=b,
        H7a=h,
        state_order=list(write.STATES),
        figure_D7_1=fig,
    )


def summarize_equal(rows):
    c, d, e, h = {}, {}, {}, {}
    fig = dict(a={}, b={}, conditions=[], methods=list(selection.METHODS))
    for condition, sub in conditions(rows).items():
        c[condition] = selection.overall(sub)
        d[condition] = {k: selection.paired(sub, k) for k in selection.CONTROLS}
        if condition == "C0":
            continue
        fig["conditions"].append(condition)
        e[condition] = selection.descriptive(sub)
        judgments = h[condition] = {
            k: selection.judgment(sub, k) for k in selection.CONTROLS
        }
        for panel, (key, metric) in zip(
            ("a", "b"), selection.RATES.items(), strict=True
        ):
            values = {k: v["single"][key] for k, v in judgments.items()}
            fig[panel][condition] = dict(
                series={
                    m: e[condition]["methods"][m][metric] for m in selection.METHODS
                },
                eligible_draws=values["random"]["draws"],
                eligible_delta_pp=values,
            )
    return dict(rounds=rows, D10c=c, D10d=d, D10e=e, H7b=h, figure_D7_2=fig)


def case_windows(root, groups, tables):
    """只按冻结的中位数规则取回案例。坐标数组采用窗口帧、原槽位、COCO 关节序。"""
    chosen = defaultdict(list)
    for panel in tables["2.1"]["figure_D5"]:
        if p := panel["case"]:
            chosen[panel["condition"], p["draw"]].append(
                ("D5_" + panel["condition"], p)
            )
    density = tables["2.2A"]["density"]
    for category, p in density["cases"].items():
        if p:
            chosen[density["condition"], p["draw"]].append(("D6_" + category, p))
    result = {}
    for (c, d), targets in chosen.items():
        for info, z, truth, scales, row in joined(root, *groups[c, d]):
            for name, p in targets:
                if p["token"] != info["token"]:
                    continue
                v, a, slot, j, t = p["key"]
                person = int(np.flatnonzero(z["persons"] == slot).item())
                i = p["alarm_index"]
                b = row["writeback"]
                need(
                    v == info["video"]
                    and a == info["anchor"]
                    and list(b["idx"][i, 1:]) == [t, person, j],
                    "Wrong selected point",
                )
                candidates = {}
                for method, r in {"ITRC": b, **row.get("direct", {})}.items():
                    candidates[method] = dict(
                        source=int(r["source"][i]),
                        valid=bool(r["available"][i]),
                        reference_frames=r["ref_frames"][i].tolist(),
                        xy=r["candidate_xy"][i].tolist() if r["available"][i] else None,
                    )
                result[name] = dict(
                    info=info,
                    point=p,
                    frame_numbers=z["source_frames"].tolist(),
                    scale=float(scales[person]),
                    observed=z["observed"][:, person].tolist(),
                    reference_observed=truth["reference_observed"][:, person].tolist(),
                    artificial_missing=truth["missing"][:, person].tolist(),
                    reference=truth["reference"][:, person].tolist(),
                    input=z["raw"][:, person].tolist(),
                    filled=z["filled"][:, person].tolist(),
                    temporary=z["temporary"][:, person].tolist(),
                    full=zdict(b, person, j, i),
                    candidates=candidates,
                )
            if all(name in result for name, _ in targets):
                break
    need(len(result) == sum(map(len, chosen.values())), "Missing case")
    return result


def zdict(b, person, j, i):
    return dict(
        xoff=b["after_offsets"][:, person].tolist(),
        joint=j,
        accepted=bool(b["decision"][i]),
        left=int(b["left"][i]),
        right=int(b["right"][i]),
        span=int(b["span"][i]),
        available=bool(b["available"][i]),
        fallback=bool(b["fallback_used"][i]),
        pad=float(b["score"][i]),
        used=b["used"][i].tolist(),
        ext=float(b["ext"][i]) if np.isfinite(b["ext"][i]) else None,
        abs=float(b["abs"][i]) if np.isfinite(b["abs"][i]) else None,
    )


def combine(rolls, controls, plan):
    tables = {
        "2.1": summarize_direct(rolls["2.1"]),
        "2.2A": summarize_ranking(rolls["2.2A"], plan),
        "2.2B": gates.summary(controls["limb"], ["limb", "full"]),
        "2.3A1": gates.summary(controls["retain"], ["retain", "full"]),
        "2.3B": summarize_writes(rolls["2.3B"]),
        "2.3C": summarize_equal(rolls["2.3C"]),
    }
    need(
        {k: len(v["rounds"]) for k, v in tables.items()}
        == {"2.1": 9, "2.2A": 15, "2.2B": 10, "2.3A1": 10, "2.3B": 16, "2.3C": 16},
        "Incomplete table set",
    )
    writes = {r["group"]: r for r in rolls["2.3B"]}
    for r in tables["2.2B"]["rounds"] + tables["2.3A1"]["rounds"]:
        b = writes[r["group"]]
        need(
            r["no_evidence"] == b["M"]
            and r["full"]["modified"] == b["full"]["modified"]
            and math.isclose(
                r["full"]["error_sum"], b["full"]["error_sum"], abs_tol=1e-12
            ),
            "Full SCG results differ between tables",
        )
    return numeric(tables)


def evaluate(root, groups, dest):
    plan = checked_json(root / "selection-plan.json", PLAN)
    need(
        plan["test_predictions"] == sha(root / "test.index.json"),
        "Selection plan origin mismatch",
    )
    freeze = FREEZE
    checked_json(root.parent / "analysis-freeze.json", freeze)
    files = {"plan": PLAN, "analysis_freeze": freeze}
    controls = {"limb": [], "retain": []}
    rolls = defaultdict(list)
    for c, d in sorted(groups):
        key = stage.pairs.version_key(c, d)
        result, files[key] = round_data(root, groups[c, d], dest, controls)
        for k, v in result.items():
            rolls[k].append(v)
        print(now(), key, files[key]["summary"], flush=True)
    tables = combine(rolls, controls, plan)
    save(dest / "cases.json", case_windows(root, groups, tables))
    files["cases"] = sha(dest / "cases.json")
    return tables, files
