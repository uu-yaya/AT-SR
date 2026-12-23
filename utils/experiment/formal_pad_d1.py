"""D1：验封后的同点转移和预定选例。验证集仅核实规则及资格，不纳入测试表。"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from collections import defaultdict


from utils.io import need, sha, now, save
from . import formal_pad as pred, formal_pad_review as review
from .formal_pairs import versions, version_key
from .pad_contract import checked_json, ROOT
from .inputs.build import fingerprint
from .scoring import (
    pad_alarms as alarms,
    pad_metrics as metrics,
    pad_transitions as moves,
)
from .scoring import pad_cases as cases, pad_case_trace as trace, pad_reports

V_PIN = "5239e56df81954e6ee8063b35a3eb8ae6c92c9a13c97404e0a081d1cfc5567e5"
T_PIN = "d4bb1e98e8b9ed5c3370ab9a37ecc28e1e1b2683ebe028305bdce13bbc081cd2"
CONDITIONS = ["C0", "C1", "C2", "C4", "C5", "C6"]


def rules():
    files = (
        "pad_cases",
        "pad_case_trace",
        "pad_alarms",
        "pad_transitions",
        "pad_metrics",
        "pad_reports",
        "pad_pair",
        "detection",
    )
    impl = {k: sha(ROOT / "utils/experiment/scoring" / (k + ".py")) for k in files}
    return dict(
        implementation=impl,
        reader=sha(review.__file__),
        calibration=pred.CAL,
        classes=cases.GROUPS,
        reasons=cases.REASONS,
        order=cases.ORDER,
        thresholds=pred.G,
        conditions=CONDITIONS,
        offsets=["C5", "C6"],
        draws=[1, 2, 3],
        clean_in_first=True,
        groups="largest count, first on ties",
        distance="absolute difference from frozen threshold, nearest exact median, then key",
        missing="record count and omit",
    )


def verified(root, split):
    if split == "validation":
        previous = checked_json(
            root / "evaluation" / "validation" / "report.json", V_PIN
        )["seal"]
    else:
        need(split == "test", "Invalid split")
        previous = checked_json(root / "test-seal.json", T_PIN)
    evidence = review.seal(root, split)
    need(evidence == previous, "Wrong sealed identity")
    return evidence


def run(root, split):
    evidence = verified(root, split)
    out = root / "evaluation" / split / "D1"
    out.mkdir(parents=True)
    scope = CONDITIONS if split == "test" else ["C0", "C4", "C5"]
    points = {k: [] for k in cases.GROUPS}
    modules = {"metrics": metrics, "transitions": moves, "alarms": alarms}
    reports = {k: [] for k in modules}
    files = {}
    c0 = {}
    sources = {}
    groups = []
    for c, d in versions(split):
        if c not in scope:
            continue
        batch = []
        totals = Counter()
        debug = Counter()
        for m, rec, y in review.linked(root, evidence, c, d):
            row = review.pair(m, rec, y)
            a, b = rec["A"], rec["B"]
            row["rates"] = pad_reports.clip_rates(dict(A=a, B=b), y)
            row["analysis"] = {k: fn.clip(row, a, b, y) for k, fn in modules.items()}
            detail = row["analysis"]
            if c in ("C5", "C6"):
                moves.verify(detail["transitions"], a, b, y)
            elif c in ("C0", "C1", "C2"):
                need(not y["offset"].any(), "Unexpected injected offset")
            if c == "C0":
                c0[m["source_id"]] = row["group"]
            elif c == "C4":
                need(c0[m["source_id"]] == row["group"], "Changed C0/C4 complete group")
            totals[row["group"]] += 1
            alarms.verify(detail["alarms"], a, b, y)
            for delta in detail["alarms"]["changes"]:
                debug[(delta["change"], delta["part"], delta["distance"])] += 1
            detail["cases"] = list(cases.candidates(row, rec, pred.G))
            cases.verify_candidates(row, b)
            sources[m["token"]] = (c, d)
            for kind, index, group, reason, score in detail["cases"]:
                _, (p, j, t) = cases.source(row, kind, index)
                key = (m["video"], m["anchor"], p, j, t, int(c[1:]))
                points[kind].append(
                    cases.Point(m["token"], index, key, d, group, reason, score)
                )
            batch.append(row)
        rates = pad_reports.round_counts([m["rates"] for m in batch])
        for k, fn in modules.items():
            data = fn.round_data(c, batch, rates)
            if data is not None:
                reports[k].append(
                    dict(
                        condition=c,
                        draw=d,
                        seed=batch[0]["seed"],
                        clips=len(batch),
                        rates=rates,
                        **data,
                    )
                )
        groups.append(
            dict(
                condition=c,
                draw=d,
                counts=dict(totals),
                change_part_distance_count=[[*k, v] for k, v in debug.items()],
            )
        )
        name = version_key(c, d) + ".jsonl.gz"
        files[name] = review.compress(out / name, batch)
        print(now(), name, len(batch), flush=True)
    tables = {k: fn.export(reports[k]) for k, fn in modules.items()}
    choices = {k: cases.choose(k, v, scope, pred.G) for k, v in points.items()}
    cases.check_counts(choices, tables)
    lookup = defaultdict(dict)
    for k, result in choices.items():
        cases.verify_choice(k, result, points[k])
        if result["chosen"]:
            token = result["chosen"]["token"]
            lookup[sources[token]][token] = k
    for (c, d), located in lookup.items():
        for m, rec, y in review.linked(root, evidence, c, d):
            if (kind := located.pop(m["token"], None)) is not None:
                chosen = choices[kind]["chosen"]
                v, a, p, j, t, _ = chosen["key"]
                need((v, a) == (m["video"], m["anchor"]), "Selected member mismatch")
                example = trace.describe(rec, y, p, j, t, pred.G)
                trace.verify(example, rec["B"], y, p, j, t)
                need(
                    example["B"]["decision"] == (chosen["reason"] or chosen["group"]),
                    "Selection class mismatch",
                )
                choices[kind].update(member=m, case=example)
        need(not located, "Missing selected case")
    path = out / "report.json"
    report = dict(
        mode="Formal",
        split=split,
        quantitative=split == "test",
        time=now(),
        conditions=scope,
        seal=fingerprint(evidence),
        rules=rules(),
        implementation=sha(__file__),
        round_sources=files,
        tables=tables,
        checks=groups,
        figure_D1e=choices,
    )
    save(path, report)
    print(
        path,
        sha(path),
        fingerprint(rules()),
        {k: v["state"] for k, v in choices.items()},
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("validation", "test"))
    args = p.parse_args()
    run(args.root, args.split)
