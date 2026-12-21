"""实验 1.4 共用完整 PAD 的封存和位置核对。先验全部预测，后读评价侧。"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from utils.readers.anatomy import torso_scales
from utils.readers.registry import audit_factory
from ..inputs import acceptance, pad as inputs
from ..inputs.acceptance import compare
from ..inputs.batch import matrix_config
from ..inputs.batch_records import versions
from ..inputs.directions import verify_landing
from ..inputs.offset_inputs import AMPLITUDES
from ..pad_contract import ROOT, arrays, attempt, checked_json, checked_ref
from ..predict.handoff import _serial
from ..predict.pad_policies import verified
from ..predict.pad_trace import ScoreReason
from . import pad, pad_amplitude as amplitude, pad_endpoints as endpoints
from . import pad_endpoint_stats as stats
from .detection import aggregate_detection_metrics, detection_metrics


@dataclass
class Entry:
    root: Path
    run: Path
    row: dict
    pred: dict
    src: dict


def parser():
    p = argparse.ArgumentParser(
        description="完整 PAD 偏移点配对复核", allow_abbrev=False
    )
    p.add_argument(
        "--score-pad-offsets", dest="study", choices=["A", "B"], required=True
    )
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--calibration-run", type=Path, required=True)
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--compound", choices=["C5", "C6"], action="append")
    p.add_argument("--without-mcti", type=Path, nargs="+")
    return p


def open_run(stack, run, receipt, scheme="B"):
    base = run.parents[1]
    checked_ref(base / "seals" / (run.name + ".ref"))
    if scheme == "B":
        checked_ref(base / "baseline.ref")
    prepared, items, preds = pad.unseal(run, base / "private.json", receipt)
    spec = prepared["config"]
    compare("scheme", receipt["detector"]["scheme"], scheme)
    compare("scope", prepared["scope"], spec["scope"])
    source = stack.enter_context(inputs.accepted(spec))
    root, rows, originals, ref = source
    compare("P0 reference", prepared["batch"], ref)
    if scheme == "B":
        compare("input schema", spec["schema"], inputs.pad_scope.BASELINE)
        compare("offsets", prepared["offsets"], inputs.pad_scope.offsets(rows))
    pad.verify_inputs(run, prepared, items, preds, root, rows, originals, receipt)
    receipt.pop("current", None)
    receipt.update(config=spec, actual=len(rows))
    return [
        Entry(root, run, row, pred, originals[row["source_id"]])
        for row, pred in zip(rows, preds, strict=True)
    ]


def study_levels(rec):
    spec = rec["sources"][0]["config"]
    receipt = checked_json(Path(spec["batch_receipt"]), spec["batch_sha256"])
    adapter = receipt["upstream"][0]["versions"]["reader"]["adapter"]
    matrix = matrix_config(ROOT, audit_factory(adapter))
    levels = matrix["subsets"][rec["experiment"]]
    if spec["split"] == "validation":
        levels = [c for c in levels if c in matrix["validation"]["2.3A2"]]
    rec.update(split=spec["split"], scope=spec["scope"], matrix=matrix["sha256"])
    return [f"C{i}" for i in levels]


def inventory(groups, levels, rec):
    lookup: dict = {}
    roster: dict = {}
    # 每项独立预测均须覆盖同一份物理片段清单，按版本相加会重复计算片段。

    for group, seal in zip(groups, rec["sources"], strict=True):
        compare("scope", seal["scope"], rec["scope"])
        compare("split", seal["config"]["split"], rec["split"])
        current: dict = {}
        for e in group:
            row = e.row
            physical = row["split"], row["video"], row["anchor"]
            compare(
                f"source roster {physical}",
                row["source_id"],
                current.setdefault(physical, row["source_id"]),
            )
        if not roster:
            roster = current
        compare("source roster", current, roster)
        spec = seal["config"]
        ref = checked_json(Path(spec["batch_receipt"]), spec["batch_sha256"])
        versions_used = ref["upstream"][0]["versions"]
        binding = dict(
            protocol=ref["protocol"],
            b2=ref["b2"] if rec["scope"] == "registered-Verify" else ref.get("b2"),
            source={
                k: versions_used[k]
                for k in ("dataset_sha256", "source_reader_sha256", "reader")
            },
        )
        compare("P0 version", binding, rec.setdefault("basis", binding))
        selected = 0
        for e in group:
            r = e.row
            c = r["condition"]
            if c not in levels:
                continue
            sid = r["source_id"]
            key = (c, r["draw"], sid)
            need(key not in lookup, f"Duplicate PAD member {key}")
            lookup[key] = e
            selected += 1
        need(selected, "No applicable PAD members in run")
        seal["selected"] = selected
    sources = set(roster.values())
    need(len(sources) == len(roster), "Repeated identity in source roster")
    rec.update(conditions=levels, expected=len(versions(levels)) * len(roster))
    for c, d in versions(levels):
        for sid in sources:
            need(
                (c, d, sid) in lookup, f"Missing PAD member {c}, draw={d}, source={sid}"
            )
    compare("inventory size", len(lookup), rec["expected"])
    return lookup, sorted(sources)


def identities(entries):
    first = entries[0]
    for e in entries[1:]:
        for key in (
            "split",
            "draw",
            "seed",
            "video",
            "anchor",
            "source_id",
            "screening",
            "off_id",
            "direction_id",
        ):
            compare(key, e.row[key], first.row[key])
        compare("source mapping", e.src, first.src)
    sparse = acceptance.records(first.root, [first.row])
    selection = sparse["off_id"][first.row["off_id"]]
    directions = sparse["direction_id"][first.row["direction_id"]]
    points = directions["points"]
    compare("ordered positions", [p["point"] for p in points], selection["points"])
    compare("offset count", len(points), selection["N"])
    return points


def load(e, scheme="B"):
    z = arrays(e.run / (e.pred["token"] + ".npz"), e.pred["sha256"])
    compare("point scheme", z["scheme"].item(), scheme)
    return z


def observe(e, z, truth, points, policy):
    """从每档自己的中心及相邻分数核对资格和峰位，保留中心缺分原因。"""
    compare("original slots", z["persons"].tolist(), e.src["persons"])
    compare("source frames", z["source_frames"].tolist(), e.src["frames"])
    ref = truth["reference_observed"]
    scales, _ = torso_scales(truth["reference"], ref, policy["joints"])
    need(
        np.array_equal(z["observed"], ref & ~truth["missing"] & ~z["nonfinite"]),
        "Wrong observation mask",
    )
    gate = policy["threshold"]
    c = e.row["condition"]
    k = AMPLITUDES[c]
    expected = np.zeros_like(truth["offset"])
    scores = []
    for i, p in enumerate(points):
        m, j, t = p["point"]
        loc = t, m, j
        need(
            2 <= t <= 17
            and not expected[loc]
            and ref[loc]
            and not truth["missing"][loc],
            f"Invalid offset {loc}",
        )
        expected[loc] = True
        compare("offset order", p["order"], i)
        compare("source frame", p["frame"], int(z["source_frames"][t]))
        compare("reference scale", p["scale"], float(scales[m]))
        compare("direction", truth["direction"][loc].tolist(), p["unit"])
        xy = z["raw"][loc]
        verify_landing(
            truth["reference"][loc], p["scale"], k, p["angle"], p["unit"], xy
        )
        idx = t - 2, m, j
        sl = slice(t - 2, t + 1), m, j
        triple = z["pre_score"][sl]
        valid = z["score_valid"][sl]
        reason = z["score_reason"][sl]
        need(
            np.array_equal(valid, np.isfinite(triple))
            and np.array_equal(valid, reason == 0),
            f"Invalid centre score mask at {loc}",
        )
        can = bool(z["detection_domain"][loc] and valid.all())
        peak = bool(can and triple[1] > triple[0] and triple[1] >= triple[2])
        centre = float(triple[1]) if valid[1] else None
        code, strict = amplitude.classify(centre, can, peak, gate)
        compare(
            f"PAD decision at {loc}",
            [bool(z[name][idx]) for name in ("can", "peak", "alarm")],
            [can, peak, code == 3],
        )
        scores.append(
            dict(
                xy=xy.tolist(),
                score=centre,
                reasons=reason.tolist(),
                state=code,
                above_nonpeak=strict,
            )
        )
    need(np.array_equal(expected, truth["offset"]), f"Offset positions differ for {c}")
    rates = detection_metrics(
        frames=z["frames"],
        detection_domain=z["detection_domain"],
        can=z["can"],
        alarm=z["alarm"],
        reference_observed=ref,
        offset=truth["offset"],
        missing=truth["missing"],
    )
    member = inputs.member(e.row, e.src)
    member.update(
        prediction=e.pred["sha256"],
        metrics=rates,
        points=scores,
        miss_id=e.row.get("miss_id"),
    )
    return member


def detail(entries, policy, *, gaps=False, companions=None):
    points = identities(entries)
    z = load(entries[0])
    truth = pad.truth_arrays(entries[0].root, entries[0].row)
    row = entries[0].row
    refs = []
    for p in points:
        m, j, t = p["point"]
        refs.append(
            dict(
                point=p["point"],
                person=int(z["persons"][m]),
                frame=p["frame"],
                angle=p["angle"],
                unit=p["unit"],
                scale=p["scale"],
                reference=truth["reference"][t, m, j].tolist(),
            )
        )
    clip = dict(
        off_id=row["off_id"],
        direction_id=row["direction_id"],
        screening=row["screening"],
        ordered=refs,
        members={},
    )
    for i, e in enumerate(entries):
        data = z if not i else load(e)
        actual = truth if not i else pad.truth_arrays(e.root, e.row)
        for field in ("reference", "reference_observed", "direction", "offset"):
            need(
                np.array_equal(actual[field], truth[field], equal_nan=True),
                f"Different paired {field}",
            )
        c = e.row["condition"]
        member = observe(e, data, actual, points, policy)
        if gaps:
            without = None
            if companions is not None and c != "C4":
                side = companions[c, row["draw"], row["source_id"]]
                compare(
                    "D1(c) member",
                    inputs.member(side.row, side.src),
                    inputs.member(e.row, e.src),
                )
                compare(
                    "D1(c) public input",
                    side.pred["restricted_id"],
                    e.pred["restricted_id"],
                )
                compare(
                    "D1(c) offsets",
                    inputs.pad_scope.offsets([side.row]),
                    inputs.pad_scope.offsets([e.row]),
                )
                without = load(side, "A")
                member["without_mcti_sha256"] = side.pred["sha256"]
            endpoints.bind(member, data, actual, [p["point"] for p in points], without)
        clip["members"][c] = member
    return clip


def evaluate(file, lookup, sources, rec, companions=None):
    levels = rec["conditions"]
    rounds: dict = {c: [] for c in levels}
    gaps = rec["experiment"] == "1.4B"
    comparisons: dict = {c: [] for c in levels[1:]} if gaps else {}
    actual = 0
    with file.open("x", encoding="utf8") as stream:
        for _, d in versions(["C4"]):
            metrics: dict = {c: [] for c in levels}
            counts: dict = {c: [] for c in levels}
            grouped: dict = {c: {g: [] for g in stats.GROUPS} for c in comparisons}
            destinations = {
                c: ([0, 0, 0] if companions is not None else None) for c in comparisons
            }
            seeds = set()
            for sid in sources:
                rec["current"] = dict(draw=d, source_id=sid)
                entries = [lookup[c, d, sid] for c in levels]
                seeds.add(entries[0].row["seed"])
                clip = detail(entries, rec["policy"], gaps=gaps, companions=companions)
                if gaps:
                    endpoints.collect(
                        clip, rec["policy"]["threshold"], grouped, destinations
                    )
                for c, m in clip["members"].items():
                    metrics[c].append(m["metrics"])
                    counts[c].extend(
                        (p["state"], p["above_nonpeak"]) for p in m["points"]
                    )
                    actual += 1
                stream.write(
                    json.dumps(clip, allow_nan=False, separators=(",", ":")) + "\n"
                )
            need(len(seeds) == 1, "Different seeds within draw")
            for c in levels:
                rates = aggregate_detection_metrics(metrics[c])
                row = amplitude.population(counts[c], rates["rec"]["numerator"])
                compare("Rec denominator", row["total"], rates["rec"]["denominator"])
                row.update(
                    metrics=rates, draw=d, seed=next(iter(seeds)), clips=len(sources)
                )
                rounds[c].append(row)
            for c, batch in comparisons.items():
                rates_by_condition = {
                    name: rs[-1]["metrics"] for name, rs in rounds.items()
                }
                batch.append(
                    stats.round_data(
                        grouped[c],
                        rates_by_condition,
                        c,
                        d,
                        next(iter(seeds)),
                        destinations[c],
                    )
                )
    compare("scored members", actual, rec["expected"])
    rec.pop("current")
    rec["actual"] = actual
    if gaps:
        return dict(states=amplitude.STATES, **endpoints.report(rounds, comparisons))
    return amplitude.curves(levels, rounds)


def companion_index(stack, paths, rec, sources):
    d1: dict = dict(scope=rec["scope"], split=rec["split"], sources=[])
    rec["d1"] = d1
    groups = []
    for path in paths:
        seal: dict = {}
        d1["sources"].append(seal)
        groups.append(open_run(stack, path.absolute(), seal, "A"))
    lookup, ids = inventory(groups, rec["conditions"][1:], d1)
    compare("D1(c) source set", ids, sources)
    compare("D1(c) basis", d1["basis"], rec["basis"])
    return lookup


def score(study, runs, calibration_run, rescore, compound=None, without_mcti=None):
    runs = [r.absolute() for r in runs]
    need(
        all(
            r.is_dir()
            and r.resolve() == r
            and r.parent.name == "runs"
            and r.parents[2].name == "Verify"
            for r in runs
        ),
        "Expected PAD Verify runs",
    )
    dest = runs[0].parents[1] / "scores" / ("1.4" + study)
    dest.mkdir(parents=True, exist_ok=True)
    with attempt(dest, "atsr-score") as rec, ExitStack() as stack:
        rec.update(
            experiment="1.4" + study,
            formal=False,
            impact="1.4" + study,
            independent="Other complete PAD runs and previous reports remain available",
            recovery="Restore the matching seal or explicitly prepare and predict the failed inputs, then rescore",
            requested_runs=list(map(str, runs)),
            requested_compounds=compound,
            calibration_run=str(calibration_run),
            expected_check="One complete PAD record per registered source, condition and draw, with matching ordered offsets and calibration",
            rescore=rescore,
            sources=[],
            score_reasons={s.name: int(s) for s in ScoreReason},
            implementation={
                p: sha(Path(__file__).with_name(p))
                for p in (
                    "pad.py",
                    "pad_offsets.py",
                    "pad_amplitude.py",
                    "pad_metrics.py",
                    "detection.py",
                )
            },
        )
        need(
            study == "B" or (not compound and not without_mcti),
            "Endpoint options require B",
        )
        if study == "B":
            rec["implementation"].update(
                {
                    p: sha(Path(__file__).with_name(p))
                    for p in (
                        "pad_endpoints.py",
                        "pad_endpoint_stats.py",
                        "pad_transitions.py",
                    )
                }
            )
        groups = []
        for r in runs:
            source: dict = {}
            rec["sources"].append(source)
            groups.append(open_run(stack, r, source))
        levels = study_levels(rec)
        if compound:
            need(
                len(set(compound)) == len(compound) and set(compound) <= set(levels),
                "Invalid compound selection",
            )
            levels = [c for c in levels if c == "C4" or c in compound]
        lookup, sources = inventory(groups, levels, rec)
        companions = (
            companion_index(stack, without_mcti, rec, sources) if without_mcti else None
        )
        with _serial:
            rec["policy"] = verified(
                calibration_run,
                "G",
                rec["scope"],
                rec["sources"][0]["detector"]["parameters"]["threshold"],
            )
        name = uuid4().hex
        rec["output"] = str(dest / name / "report.json")
        with TemporaryDirectory(dir=dest) as tmp:
            file = Path(tmp) / "members.jsonl"
            result = evaluate(file, lookup, sources, rec, companions)
            save(
                Path(tmp) / "report.json",
                dict(
                    rec,
                    ok=True,
                    result=result,
                    members=file.name,
                    members_sha256=sha(file),
                ),
            )
            Path(tmp).rename(dest / name)
        return dest / name / "report.json"
