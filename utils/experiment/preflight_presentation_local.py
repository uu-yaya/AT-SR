"""F12 的训练统计夹具、抽样和检测证据。仅从合成封存串联点位与原分母。"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import fsum, isfinite
from statistics import mean, median

import numpy as np

from utils.io import need
from . import preflight_pair_contract as pairs
from . import preflight_source_volleyball as source
from .inputs import weight_evidence
from .preflight import digest
from .preflight_pad import _AMPLITUDE
from .scoring import pad_alarms, pad_amplitude, pad_endpoint_stats as ep
from .scoring.detection import aggregate_detection_metrics

GROUPS = {
    "recovered_hit": ("alarm",),
    "recovered_missed": ("nonpeak", "below"),
    "loss": ("undecidable", "nonpeak", "below"),
    "added": ("alarm",),
}
TRANSFER = {
    (0, 2): "recovered_hit",
    (0, 1): "recovered_missed",
    (2, 0): "loss",
    (2, 1): "loss",
}


def sampling(manifest, roster):
    proof = pairs.synthetic_b2()
    need(digest(proof) == manifest["b2"], "Different F03 frozen evidence")
    training = proof["training"]
    full = training["estimate"]
    samples = [np.repeat([1.0, 2.0], [1800 - n, n]) for n in full["exceed"]]
    need(
        digest([v.tolist() for v in samples]) == training["samples"],
        "Different training statistics fixture",
    )
    # P0 的单一人工样本没有视频身份。只在此表的压力测试中分片，不替换估权依据。
    shards = {
        f"fixture-{i:02d}": [v[(i + j) % 31 :: 31] for j, v in enumerate(samples)]
        for i in range(31)
    }
    rows, tail = weight_evidence.analyze(shards)
    original = next(r for r in rows["levels"] if r["level"] == "P99.9")
    need(
        all(original[k] == v for k, v in full.items())
        and len(rows["leave_one_out"]) == 186,
        "Changed aggregate or incomplete synthetic leave-one-out",
    )
    artificial = dict(
        source="fixture-tail.v1/31-artificial-shards",
        observed_videos=False,
        original_samples=training["samples"],
        partition="joint j in shard i starts at (i+j)%31 with stride 31",
        members={k: digest([a.tolist() for a in v]) for k, v in shards.items()},
    )
    result = {
        "motion-tail": dict(
            evidence=artificial,
            tail={k: v.tolist() for k, v in tail.items()},
            levels=[
                {k: x[k] for k in ("level", "threshold", "n", "total")}
                for x in rows["levels"]
            ],
        ),
        "weight-stability": dict(
            evidence=artificial,
            **{k: rows[k] for k in ("table24", "levels", "leave_one_out")},
        ),
    }
    dist = {}
    common = {}
    for condition, group in (("C4", "weighted"), ("C13", "uniform")):
        rounds = []
        for draw in (1, 2, 3):
            counts = np.zeros(17, dtype=int)
            tokens = []
            for rec, src, truth in roster[condition, draw]:
                item = manifest["records"]["off_id"][src["off_id"]]
                idx = item["points"]
                need(
                    item["group"] == group
                    and item["N"] == len(idx)
                    and sorted(idx)
                    == np.argwhere(truth["offset"].transpose(1, 2, 0)).tolist(),
                    "Wrong sampling member, point list or denominator",
                )
                pair = (src["source_id"], draw)
                plan = [item[k] for k in ("N", "pool", "screening")]
                if group == "weighted":
                    need(
                        item["weights"] == full["weights"]
                        and item["b2"] == manifest["b2"],
                        "Wrong B2 sampling weights",
                    )
                    common[pair] = plan
                else:
                    need(
                        "weights" not in item
                        and "b2" not in item
                        and common[pair] == plan,
                        "Wrong paired sampling plan",
                    )
                counts += truth["offset"].sum((0, 1))
                tokens.append(rec["token"])
            n = int(counts.sum())
            p = (counts / n).tolist() if n else None
            row = dict(
                draw=draw,
                condition=condition,
                tokens=tokens,
                counts=counts.tolist(),
                denominator=n,
                proportions=p,
            )
            if group == "weighted":
                row["tvd"] = (
                    fsum(abs(x - y) for x, y in zip(p, full["weights"], strict=True))
                    / 2
                    if n
                    else None
                )
            rounds.append(row)
        valid = [x["proportions"] for x in rounds if x["denominator"]]
        dist[group] = dict(
            rounds=rounds,
            mean_proportions=[mean(col) for col in zip(*valid, strict=True)]
            if valid
            else None,
        )
    result["joint-sampling"] = dict(
        training=training, freeze=proof["freeze"], distribution=dist
    )
    return result


def nearest(rows, value, identity):
    values = [Fraction(value(x)) for x in rows]
    centre = median(values)
    return min(rows, key=lambda x: (abs(Fraction(value(x)) - centre), identity(x)))


def _example(kind, points, gate):
    batches = []
    chosen = None
    for draw in (1, 2, 3):
        current = [p for p in points if (p["draw"] or 1) == draw]
        counts = {g: sum(p["group"] == g for p in current) for g in GROUPS[kind]}
        need(sum(counts.values()) == len(current), "D1(e) group mismatch")
        batches.append(dict(batch=draw, total=len(current), counts=counts))
        if chosen is not None or not current:
            continue
        group = max(counts, key=counts.get)
        valid = [p for p in current if p["group"] == group]
        if group == "undecidable":
            reasons = Counter(p["reason"] for p in valid)
            reason = max(("window", "scale", "scores"), key=lambda k: reasons[k])
            chosen = min(
                (p for p in valid if p["reason"] == reason), key=lambda p: p["key"]
            )
        else:
            chosen = nearest(
                valid,
                lambda p: abs(Fraction(p["score"]) - Fraction(gate)),
                lambda p: p["key"],
            )
    return dict(batches=batches, chosen=chosen, reason=None if chosen else "no_case")


def _detection(versions, roster, gate):
    examples = defaultdict(list)
    rounds = []
    for row in versions:
        c, d = row["condition"], row["draw"]
        batch = []
        for (rec, src, truth), m in zip(roster[c, d], row["members"], strict=True):
            a, b = rec["A"], rec["B"]
            alarms = pad_alarms.clip(src, a, b, truth)
            pad_alarms.verify(alarms, a, b, truth)
            batch.append(dict(analysis=dict(alarms=alarms)))
            candidates = [
                (TRANSFER[x, y], t, s, j)
                for t, _, s, j, x, y, _ in m.get("points", [])
                if (x, y) in TRANSFER
            ]
            candidates.extend(
                ("added", v["frame"], v["person"], v["joint"])
                for v in alarms["changes"]
                if v["change"] == "added"
            )
            for kind, t, slot, j in candidates:
                p = int(np.flatnonzero(b["persons"] == slot)[0])
                k = t - 2, p, j
                reason = None
                if not b["can"][k]:
                    group = "undecidable"
                    reason = (
                        "window"
                        if b["reject"]
                        else "scale"
                        if not b["scale"][p] > 0
                        else "scores"
                    )
                else:
                    group = (
                        "alarm"
                        if b["alarm"][k]
                        else "below"
                        if b["peak"][k]
                        else "nonpeak"
                    )
                scores = {
                    z["scheme"].item(): [
                        float(x) if isfinite(x) else None
                        for x in z["pre_score"][t - 2 : t + 1, p, j]
                    ]
                    for z in (a, b)
                }
                examples[kind].append(
                    dict(
                        key=[src["video"], src["anchor"], slot, j, t, int(c[1:])],
                        token=rec["token"],
                        draw=d,
                        group=group,
                        reason=reason,
                        score=scores["B"][1],
                        scores=scores,
                        frame=int(b["source_frames"][t]),
                    )
                )
        rounds.append(
            dict(
                condition=c,
                draw=d,
                metrics={k: row["metrics"][k] for k in ("A", "B")},
                grid=row["grid"],
                alarms=pad_alarms.round_data(c, batch, row["metrics"]),
            )
        )
    return rounds, {k: _example(k, examples[k], gate) for k in GROUPS}


def _offset(rec, loc, gate):
    t, p, j = loc
    z = rec["B"]
    pos = t - 2, p, j
    x = float(z["score"][pos])
    state, _ = pad_amplitude.classify(
        x, bool(z["can"][pos]), bool(z["peak"][pos]), gate
    )
    return dict(
        score=x if isfinite(x) else None,
        state=state,
        reasons=z["score_reason"][t - 2 : t + 1, p, j].tolist(),
    )


def _amplitude(versions, roster, gate):
    rounds = {}
    for c in _AMPLITUDE:
        rounds[c] = []
        for d in (1, 2, 3):
            v = versions[c, d]
            states = [m["outcomes"] for m in v["members"]]
            counts = np.sum([x["counts"] for x in states], axis=0).tolist()
            need(
                sum(counts) == v["metrics"]["B"]["rec"]["denominator"], "D4 population"
            )
            rounds[c].append(dict(draw=d, total=sum(counts), counts=counts))
    result = {}
    for c in ("C5", "C6"):
        rows = []
        for d in (1, 2, 3):
            groups = {k: [] for k in ep.GROUPS}
            refs = []
            for (base, _, _), (rec, src, truth), m in zip(
                roster["C4", d], roster[c, d], versions[c, d]["members"], strict=True
            ):
                ends = set(m["endpoints"]["endpoint"])
                for i, (p, j, t) in enumerate(
                    np.argwhere(truth["offset"].transpose(1, 2, 0)).tolist()
                ):
                    loc = t, p, j
                    name = "endpoint" if i in ends else "nonendpoint"
                    need(
                        np.array_equal(base["B"]["raw"][loc], rec["B"]["raw"][loc]),
                        "Mismatched C4 endpoint",
                    )
                    groups[name].append(
                        ep.transition(
                            _offset(base, loc, gate), _offset(rec, loc, gate), gate
                        )
                    )
                refs.append(
                    dict(
                        base=base["token"],
                        compound=rec["token"],
                        endpoints=sorted(ends),
                    )
                )
            metrics = {k: versions[k, d]["metrics"]["B"] for k in ("C4", c)}
            rows.append(
                dict(
                    ep.round_data(groups, metrics, c, d, src["seed"], None), pairs=refs
                )
            )
        result[c] = ep.aggregate(rows)
    return pad_amplitude.curves(list(_AMPLITUDE), rounds), result


def detection(pad, test, validation_pad, validation, roster):
    v = {(x["condition"], x["draw"]): x for x in test["versions"]}
    gate = pad["parameters"]["1.1"][0]["threshold"]
    rows, examples = _detection(
        [v[tuple(k)] for k in test["matrix"]["1.1"]], roster, gate
    )
    d2 = []
    policies = []
    for c, d in test["matrix"]["1.2"]:
        r = v[c, d]
        d2.append(
            dict(
                condition=c,
                draw=d,
                metrics={
                    k: r["metrics"][k]
                    for k in ("B", "MedSub", "ScaleNorm", "PeakFilter")
                },
                groups=[m["groups"] for m in r["members"]],
                fixed_peak=r.get("fixed_peak"),
            )
        )
        policies.append(
            dict(
                condition=c,
                draw=d,
                by_joint=r["by_joint"],
                metrics={k: r["metrics"][k] for k in ("G", "J")},
            )
        )
    sweep = [
        r
        for r in validation["versions"]
        if [r["condition"], r["draw"]] in validation["matrix"]["1.3A"]
    ]
    videos = []
    for video in source.VIDEOS["test"]:
        sets = []
        for d in (None, 1, 2, 3):
            c = "C0" if d is None else "C4"
            batch = [
                m["metrics"]["G"]
                for m, (_, src, _) in zip(v[c, d]["members"], roster[c, d], strict=True)
                if src["video"] == video
            ]
            if batch:
                sets.append(
                    dict(
                        draw=d, condition=c, metrics=aggregate_detection_metrics(batch)
                    )
                )
        videos.append(
            dict(
                video=video,
                rounds=sets,
                reason=None if sets else "outside_synthetic_sample",
            )
        )
    baseline = pad["calibration_receipt"]["thresholds"][2]
    # F04 合成中心全为零，严格比较下两个非负门槛同样零报警。
    need(
        baseline["zeros"] == baseline["included"] and gate > 0,
        "Missing F04 zero-score evidence",
    )
    amp, endpoints = _amplitude(v, roster, gate)
    return {
        "detection-transitions": dict(rounds=rows),
        "detection-examples": dict(cases=examples),
        "pad-ablation": dict(
            rounds=d2, parameters=pad["parameters"]["1.2"], grouping=test["grouping"]
        ),
        "threshold-transfer": dict(
            validation=sweep,
            levels=validation_pad["parameters"]["1.3A"],
            videos=videos,
            upper_reference_pct=None,
            expected_videos=16,
            valid_videos=sum(bool(x["rounds"]) for x in videos),
            lower_reference_pct=100 * baseline["alarms"] / baseline["included"],
            train=baseline,
        ),
        "threshold-policies": dict(
            rounds=policies, parameters=pad["parameters"]["1.3B"]
        ),
        "amplitude-endpoints": dict(
            curves=amp, paired=test["paired"], endpoint_comparisons=endpoints
        ),
        "endpoint-detection": dict(comparisons=endpoints),
    }
