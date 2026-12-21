"""先逐套验封和复算，再连接 P0 真值。单侧故障不改写另一侧。"""

import codecs
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from utils.readers import pad_parts

from ..inputs import pad as source_pad
from ..inputs import pad_scope
from ..inputs.acceptance import compare
from ..pad_contract import arrays, attempt, checked_json, checked_ref
from ..predict import pad_decisions as decisions
from ..predict.handoff import _serial
from . import pad, pad_ablation, pad_peak_cost, pad_policies, pad_sweep, pad_transfer
from .detection import aggregate_detection_metrics, detection_metrics


def unseal(runs, base, rec):
    masks = {}
    receipts = {}
    source = None
    for out in runs:
        need(
            out == out.resolve() and out.parent == base / "decisions",
            "Unexpected decision path",
        )
        seal = checked_ref(base / "decision_seals" / (out.name + ".ref"))
        doc = checked_json(out / "decision.json", seal)
        rule = doc["rule"]
        rec["checking"] = rule
        need(
            doc["name"] == out.name
            and doc["entry"] == "atsr-predict"
            and doc["mode"] == "Verify"
            and doc["ok"] is True,
            "Invalid decision seal",
        )
        if source is None:
            run = base / "runs" / doc["origin"]["run"]
            source = decisions.source(run)
        origin, reg, rows = source
        compare("shared baseline", doc["origin"], origin)
        policy = decisions.contract(reg, rule, doc["policy"].get("calibration_run"))
        compare("decision policy", doc["policy"], policy)
        need(
            doc["expected"] == doc["actual"] == len(rows),
            "Incomplete decision coverage",
        )
        stored = arrays(out / "alarm.npz", doc["sha256"])
        need(
            set(stored) == {"alarm"} and int(stored["alarm"].sum()) == doc["alarms"],
            "Wrong alarm content",
        )
        masks[rule] = decisions.check_or_build(run, rows, policy, rec, stored["alarm"])
        if rule in decisions.pad_components.ABLATIONS:
            compare(
                "derived scores and eligibility", rec.pop("derived"), doc["derived"]
            )
        receipts[rule] = dict(path=str(out), sha256=seal, policy=policy)
    need(
        len(masks) == len(runs)
        and (
            len(runs) == 1
            or tuple(masks)
            in (
                decisions.PEAK,
                decisions.STRATEGIES,
                decisions.METHODS,
                decisions.SWEEP,
                ("Full", "MedSub"),
                ("Full", "ScaleNorm"),
                ("Full", "PeakFilter"),
            )
        ),
        "Wrong pair or order",
    )
    if tuple(masks) == decisions.SWEEP:
        need(
            len({r["policy"]["calibration"] for r in receipts.values()}) == 1,
            "Different sweep calibration",
        )
    if set(masks) <= set(decisions.METHODS):
        need(
            len({r["policy"]["training"] for r in receipts.values()}) == 1,
            "Different training rosters",
        )
    if tuple(masks) == decisions.STRATEGIES:
        compare(
            "paired calibration",
            receipts["G"]["policy"]["calibration"],
            receipts["J"]["policy"]["calibration"],
        )
    rec.pop("checking")
    rec.update(decisions=receipts)
    return run, masks


def evaluate(run, rows, originals, root, predictions, masks, rec):
    policies = {rule: doc["policy"] for rule, doc in rec["decisions"].items()}
    grouped = defaultdict(list)
    members = []
    holder: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    group = rec.get("group")
    ablation = set(masks) <= set(decisions.METHODS)
    for i, (row, pred) in enumerate(zip(rows, predictions, strict=True)):
        token = pred["token"]
        rec["current"] = token
        z = arrays(run / (token + ".npz"), pred["sha256"])
        truth = pad.truth_arrays(root, row)
        src = originals[row["source_id"]]
        reference = truth["reference_observed"]
        compare("slot observations", reference.sum((0, 2)).tolist(), src["slots"])
        need(
            np.array_equal(
                z["observed"], reference & ~truth["missing"] & ~z["nonfinite"]
            ),
            "Observed mask differs",
        )
        alarms = {r: v[i] for r, v in masks.items()}
        metrics = {
            r: detection_metrics(
                frames=z["frames"],
                detection_domain=z["detection_domain"],
                can=z["can"],
                alarm=a,
                reference_observed=reference,
                offset=truth["offset"],
                missing=truth["missing"],
            )
            for r, a in alarms.items()
        }
        info = source_pad.member(row, src)
        data = dict(info, metrics=metrics)
        if ablation:
            use_group = group and row["condition"] in group["conditions"]
            data["detail"] = pad_ablation.detail(
                z, truth, alarms, policies, group if use_group else None, holder
            )
        elif tuple(masks) == decisions.SWEEP:
            data.update(off_id=row.get("off_id"), direction_id=row.get("direction_id"))
            data["detail"] = pad_sweep.detail(z, truth, alarms, policies)
        elif len(masks) == 2:
            offset = truth["offset"][z["frames"]]
            background = (reference & ~truth["missing"] & ~truth["offset"])[z["frames"]]
            if tuple(masks) == decisions.STRATEGIES:
                data.update(
                    off_id=row.get("off_id"), direction_id=row.get("direction_id")
                )
                data["detail"] = pad_policies.clip(
                    z, offset, background, alarms["G"], alarms["J"], policies
                )
            else:
                data["detail"] = pad_peak_cost.clip(
                    offset, background, z["can"], *alarms.values()
                )
                counts = data["detail"]
                n, k, d = (
                    sum(counts[g][key] for g in ("apart2", "isolated")) for key in "NKD"
                )
                off, on = (metrics[label]["rec"] for label in decisions.PEAK)
                compare(
                    "peak cost counts",
                    (n, k, k - d),
                    (off["denominator"], off["numerator"], on["numerator"]),
                )
        grouped[(row["condition"], row["draw"], row["seed"])].append(metrics)
        members.append(data)
    rec.pop("current")
    rounds = [
        dict(
            condition=c,
            draw=d,
            seed=s,
            metrics={
                r: aggregate_detection_metrics(x[r] for x in items) for r in masks
            },
        )
        for (c, d, s), items in grouped.items()
    ]
    report = None
    if ablation:
        report = pad_ablation.export(members, rounds, policies, group, holder)
    elif tuple(masks) == decisions.SWEEP:
        report = pad_sweep.export(members, rounds, policies)
    elif tuple(masks) == decisions.PEAK:
        report = pad_peak_cost.export(members)
    elif tuple(masks) == decisions.STRATEGIES:
        report = pad_policies.export(members, rounds, policies["G"]["joints"])
    for row in rounds:
        row["reported"] = {
            rule: {
                k: value["value"]
                for k, value in metrics.items()
                if row["condition"] != "C0" or k in ("cov", "uar")
            }
            for rule, metrics in row["metrics"].items()
        }
    return dict(members=members, rounds=rounds, report=report)


def score(runs, private, rescore, group_run=None, transfer=False):
    paths = [r.absolute() for r in runs]
    base = paths[0].parents[1]
    need(
        base == base.resolve()
        and base.parent.name == "Verify"
        and paths[0].parent.name == "decisions",
        "Expected decision directory",
    )
    dest = base / "comparison"
    dest.mkdir(exist_ok=True)
    with attempt(dest, "atsr-score") as rec:
        rec.update(
            rescore=rescore,
            transfer=transfer,
            expected_binding="same baseline, approved scope and sealed decisions in request order",
            impact=[str(p) for p in paths],
            recovery="check first mismatch and original seals, score unaffected runs separately",
            implementation={
                p: sha(Path(__file__).with_name(p))
                for p in (
                    "pad_decisions.py",
                    "pad_peak_cost.py",
                    "pad_ablation.py",
                    "pad_sweep.py",
                    "pad_transfer.py",
                    "pad_training.py",
                    "pad_policies.py",
                    "pad.py",
                    "detection.py",
                    "pad_metrics.py",
                )
            },
        )
        with _serial:
            codecs.lookup("cp437")
            run, masks = unseal(paths, base, rec)
            if transfer:
                need(tuple(masks) == decisions.STRATEGIES, "Transfer requires G and J")
            if group_run is not None:
                pair = tuple(masks)
                need(
                    pair in (("Full", "MedSub"), ("Full", "ScaleNorm")),
                    "Grouping requires paired full and one applicable ablation",
                )
                kind, conditions = (
                    ("reference_norm", ["C0"])
                    if pair[1] == "MedSub"
                    else ("reference_scale", ["C3", "C4"])
                )
                full = rec["decisions"]["Full"]["policy"]
                bound = decisions.component_policy(group_run, kind, full["scope"])
                compare("group training", bound["training"], full["training"])
                rec.update(group=dict(kind=kind, conditions=conditions, **bound))
        prepared, items, predictions = pad.unseal(run, private.absolute(), rec)
        spec = prepared["config"]
        if set(masks) <= set(decisions.METHODS):
            need(spec["purpose"] in ("1.2", "P2-check"), "Wrong ablation purpose")
            if group_run is not None:
                need(
                    set(rec["group"]["conditions"]) & set(spec["conditions"]),
                    "No applicable group conditions",
                )
        elif next(iter(masks)) in decisions.SWEEP:
            need(
                spec["purpose"] == "1.3A" and spec["split"] == "validation",
                "Expected validation 1.3A",
            )
        elif next(iter(masks)) in decisions.PEAK:
            need(
                spec["conditions"] == ["C4"] and spec["purpose"] in ("1.2", "P2-check"),
                "Expected C4 peak cost",
            )
        else:
            need(spec["purpose"] in ("1.3B", "P2-check"), "Wrong stage B purpose")
            rec["parts_version"] = sha(pad_parts.__file__)
        for receipt in rec["decisions"].values():
            compare("decision scope", receipt["policy"]["scope"], spec["scope"])
        compare("scope", spec["scope"], prepared["scope"])
        with source_pad.accepted(spec) as (root, rows, originals, ref):
            compare("P0 reference", prepared["batch"], ref)
            compare("offset registration", prepared["offsets"], pad_scope.offsets(rows))
            pad.verify_inputs(
                run, prepared, items, predictions, root, rows, originals, rec
            )
            results = evaluate(run, rows, originals, root, predictions, masks, rec)
        if transfer:
            results["report"]["transfer"] = pad_transfer.export(results, rec, spec)
        rec.pop("expected_binding")
        rec.pop("impact")
        rec.pop("recovery")
        target = dest / (uuid4().hex + ".json")
        save(target, dict(rec, ok=True, actual=len(rows), **results))
        return target
