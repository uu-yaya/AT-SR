"""不接触评价端。用完整 PAD 已封存的分数、资格和峰值生成独立判定。"""

import codecs
import re
from pathlib import Path

import numpy as np

from utils.io import need, save, sha

from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..inputs.manifests import content
from ..inputs.pad_scope import BASELINE
from ..pad_contract import (
    attempt,
    checked_bytes,
    checked_json,
    checked_ref,
    detector,
    key,
    public_ticket,
)
from . import pad_component_fit, pad_components, pad_policies
from .handoff import _serial, only
from .pad import baseline_registration

PEAK = ("peak-off", "peak-on")
STRATEGIES = ("G", "J")
METHODS = ("Full", *pad_components.ABLATIONS)
SWEEP = tuple(f"sweep-{i}" for i in range(1, 6))
RULES = PEAK + STRATEGIES + METHODS + SWEEP


def source(run):
    base = run.parents[1]
    need(
        run == run.resolve()
        and run.parent.name == "runs"
        and base.parent.name == "Verify",
        "Expected PAD Verify run",
    )
    anchor = checked_ref(base / "seals" / (run.name + ".ref"))
    doc = checked_json(run / "predictions_frozen.json", anchor)
    need(
        doc["ok"] is True
        and doc["entry"] == "atsr-predict"
        and doc["mode"] == "Verify"
        and doc["run"] == run.name
        and doc["input_schema"] == BASELINE,
        "Invalid baseline",
    )
    compare("complete PAD", doc["detector"], detector("B"))
    reg = checked_json(base / "prepared.json", doc["preparation_sha256"])
    ticket = base / "public" / (key(reg["public"]) + ".json")
    compare(
        "preparation", baseline_registration(base, ticket), doc["preparation_sha256"]
    )
    with only(ticket):
        items, digest = public_ticket(ticket, schema=BASELINE)
    compare("ticket digest", digest, doc["public_sha256"])
    rows = checked_json(run / "predictions.json", doc["sha256"])
    need(
        len(items) == len(rows) == doc["expected"] == doc["actual"],
        "Incomplete baseline",
    )
    for item, row in zip(items, rows, strict=True):
        compare(
            "sealed member",
            item,
            dict(token=row["token"], sha256=row["observable_sha256"]),
        )
    return (
        dict(
            run=run.name,
            sha256=anchor,
            index=doc["sha256"],
            ticket=digest,
            preparation=doc["preparation_sha256"],
        ),
        reg,
        rows,
    )


def contract(reg, rule, calibration_run=None):
    need(rule in RULES, "Unknown rule")
    allowed = [
        scope
        for scope in ("registered-Verify", "synthetic-Verify")
        for purpose in (
            ("1.3A",)
            if rule in SWEEP
            else ("1.3B", "P2-check")
            if rule in STRATEGIES
            else ("1.2", "P2-check")
        )
        for peak in (True, False)
        if fingerprint([reg["public"], scope, purpose, peak]) == reg.get("permission")
        and (rule not in PEAK or peak)
    ]
    need(len(allowed) == 1, "Wrong preparation purpose or conditions for decision")
    gate = detector("B")["parameters"]["threshold"]
    policy = dict(
        rule=rule,
        scope=allowed[0],
        full_threshold=gate,
        threshold=gate,
        peak=rule not in ("peak-off", "PeakFilter"),
        implementation=sha(__file__),
    )
    if rule in SWEEP:
        policy.update(
            pad_policies.verified(
                calibration_run, "G", allowed[0], gate, level=SWEEP.index(rule)
            )
        )
    elif rule in STRATEGIES or rule == "Full":
        policy.update(
            pad_policies.verified(
                calibration_run, "G" if rule == "Full" else rule, allowed[0], gate
            )
        )
    elif rule in pad_components.ABLATIONS:
        policy.update(component_policy(calibration_run, rule, allowed[0]))
    else:
        need(calibration_run is None, "Peak cost uses fixed global threshold")
    return policy


def component_policy(run, rule, scope):
    need(run is not None, "Expected component calibration")
    run = Path(run).absolute()
    param, doc, seal = pad_component_fit.verified(run, rule, {})
    compare("component scope", doc["scope"], scope)
    values = checked_json(param, doc["parameter"])
    profile = doc["contract"]["profile"]
    compare(
        "component unit",
        values["unit"],
        "pixel"
        if rule == "ScaleNorm" or rule in pad_components.GROUPS
        else profile["unit"],
    )
    return dict(
        training=doc["public_sha256"],
        calibration_run=str(run),
        calibration=seal,
        parameter=doc["parameter"],
        unit=values["unit"],
        threshold=values["value"],
        joints=profile["joints"],
    )


def decide(z, policy, evidence=None):
    can = z["can"]
    score = z["score"]
    peak = z["peak"]
    pre = z["pre_score"]
    centre = pre[1:-1]
    expected = (
        z["detection_domain"][z["frames"]]
        & np.isfinite(pre[:-2])
        & np.isfinite(centre)
        & np.isfinite(pre[2:])
    )
    need(
        np.array_equal(can, expected) and np.array_equal(score[can], centre[can]),
        "Eligibility or score mismatch",
    )
    need(
        np.array_equal(peak, can & (centre > pre[:-2]) & (centre >= pre[2:])),
        "Peak mismatch",
    )
    need(
        np.array_equal(z["alarm"], peak & (score > policy["full_threshold"])),
        "Full alarm mismatch",
    )
    if policy["rule"] in pad_components.ABLATIONS:
        data = pad_components.variant(z, policy["rule"])
        need(np.array_equal(data["can"], can), "Common eligibility differs")
        score = data["scores"][1:-1]
        need(np.isfinite(score[can]).all(), "Missing ablation score on eligible point")
        if evidence is not None:
            evidence.append({k: content(v) for k, v in data.items()})
        return data["selected"] & (score > policy["threshold"])
    if policy["rule"] in STRATEGIES:
        compare("joint order", z["joints"].tolist(), list(range(len(policy["joints"]))))
        return pad_policies.apply(score, peak, policy["threshold"])
    mask = peak if policy["peak"] else can
    return mask & (score > policy["threshold"])


def check_or_build(run, rows, policy, rec, expected=None):
    from io import BytesIO

    output = []
    evidence: list[dict] = []
    if expected is not None:
        need(
            expected.dtype == bool and len(expected) == len(rows),
            "Wrong decision count",
        )
    for i, row in enumerate(rows):
        rec["current"] = row["token"]
        path = run / (row["token"] + ".npz")
        with (
            only(path),
            np.load(
                BytesIO(checked_bytes(path, row["sha256"])), allow_pickle=False
            ) as z,
        ):
            compare("trace token", z["token"].item(), row["token"])
            compare("trace input", z["restricted_id"].item(), row["restricted_id"])
            value = decide(z, policy, evidence)
            if expected is not None:
                need(np.array_equal(expected[i], value), "Wrong sealed decisions")
            else:
                output.append(value)
    rec.pop("current")
    if evidence:
        rec["derived"] = evidence
    if expected is None:
        return np.stack(output)
    return expected


def derive(run, name, rule, calibration_run=None):
    run = run.absolute()
    base = run.parents[1]
    need(
        run.is_dir()
        and run == run.resolve()
        and run.parent.name == "runs"
        and base.parent.name == "Verify"
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name),
        "Invalid decision request",
    )
    out = base / "decisions" / name
    out.mkdir(parents=True)
    with attempt(out, "atsr-predict") as rec, _serial:
        codecs.lookup("cp437")
        rec.update(name=name, rule=rule)
        origin, reg, rows = source(run)
        policy = contract(reg, rule, calibration_run)
        rec.update(origin=origin, policy=policy, expected=len(rows))
        mask = check_or_build(run, rows, policy, rec)
        path = out / "alarm.npz"
        np.savez_compressed(path, alarm=mask)
        receipt = out / "decision.json"
        save(
            receipt,
            dict(
                rec, ok=True, actual=len(mask), alarms=int(mask.sum()), sha256=sha(path)
            ),
        )
        seals = base / "decision_seals"
        seals.mkdir(exist_ok=True)
        with (seals / (name + ".ref")).open("x") as f:
            f.write(sha(receipt) + "\n")
        return out
