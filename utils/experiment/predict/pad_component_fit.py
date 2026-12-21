"""每个消融方案、分组分界独立登记，共享一次训练轨迹。"""

import codecs
from collections import Counter
from pathlib import Path
import re

import numpy as np
from utils.io import need, save, sha
from utils.readers import anatomy
from ..inputs.acceptance import compare
from ..inputs.build import fingerprint
from ..pad_contract import attempt, checked_json, checked_bytes, arrays, checked_ref
from . import calibration, pad, pad_training as train, pad_components as comp
from .handoff import _serial, only


def context(adapter):
    ctx = train.context(adapter)
    ctx["versions"].update(
        {Path(p).name: sha(p) for p in (__file__, comp.__file__, anatomy.__file__)}
    )
    ctx.pop("sample")
    ctx.pop("algorithm")
    return ctx


def collect(component, z, names, index, store, excluded, differences):
    if component in comp.GROUPS:
        samples, reasons = comp.group_samples(z, component, names)
        excluded.update(reasons)
        store["values"].append(samples)
        return
    derived = comp.variant(z, component)
    for field, v in derived.items():
        store[field].append(v)
    if component == "ScaleNorm":
        differences.extend(
            dict(member=index, **p) for p in comp.peak_differences(z, derived)
        )


def summarize(component, data, ctx, excluded, differences):
    unit = (
        "pixel" if component in ("ScaleNorm", *comp.GROUPS) else ctx["profile"]["unit"]
    )
    if component in comp.GROUPS:
        result = comp.boundary(component, data["values"])
        compare("boundary exclusions", result["excluded"], sum(excluded.values()))
        sample = (
            "occupied slot × frame 2–17, accepted window"
            if component == "reference_norm"
            else "occupied slot × raw window, positive torso"
        )
        return dict(
            result=result,
            unit=unit,
            sample=sample,
            exclusions=dict(excluded),
            algorithm="median",
            role="grouping",
        )
    can = data["can"]
    mask = data["selected"]
    score = data["scores"][:, 1:-1]
    filtered = component != "PeakFilter"
    alpha = ctx["profile"]["joint_alpha"]
    result = calibration.calibrate(
        score, can, mask, alpha, filtered=filtered, witness=True
    )
    cutoff = result["threshold"]
    need(
        cutoff is not None and np.isfinite(cutoff),
        "Empty or invalid ablation calibration",
    )
    data["alarm"] = calibration.alarms(score, mask, cutoff)
    compare("component alarms", int(data["alarm"].sum()), result["alarms"])
    evidence = dict(
        result=result,
        unit=unit,
        sample="common centres, nonpeak=0"
        if filtered
        else "common centres, all scores",
        algorithm="numpy.quantile linear",
        role="ablation",
        exclusions=dict(undecidable=result["excluded"]),
    )
    if component == "ScaleNorm":
        for d in differences:
            for side, tau in (
                ("pixel", cutoff),
                ("full", ctx["detector"]["parameters"]["threshold"]),
            ):
                row = d[side]
                row.update(threshold=tau, alarm=row["peak"] and row["scores"][1] > tau)
        evidence.update(
            peak_differences=differences,
            full_only=sum(p["full"]["peak"] for p in differences),
            pixel_only=sum(p["pixel"]["peak"] for p in differences),
        )
    return evidence


def parameter(doc):
    component = doc["component"]
    result = doc["result"]
    threshold = result["threshold"]
    need(
        result["included"] > 0 and np.isfinite(threshold), "Invalid component threshold"
    )
    return dict(
        component=component,
        unit=doc["unit"],
        role=doc["role"],
        value=threshold,
        scope=doc["scope"],
        mode="Verify",
        version=fingerprint(
            [
                component,
                doc["contract"],
                doc["registration_sha256"],
                doc["index"],
                doc["samples"],
                result,
            ]
        ),
    )


def fit(ticket, name, components):
    need(
        name and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name),
        "Invalid component run name",
    )
    ticket = ticket.absolute()
    base = ticket.parents[1]
    need(
        base.parent.name == "Verify"
        and ticket.parent.name == "public"
        and ticket == ticket.resolve(),
        "Expected training ticket",
    )
    run = base / "components" / name
    run.mkdir(parents=True)
    with attempt(run, "atsr-predict") as rec, _serial:
        codecs.lookup("cp437")
        need(len(set(components)) == len(components), "Duplicate component request")
        rec.update(impact=components, continuable=[], stage="training input")
        public, reg = train.public(ticket)
        ctx = context(public["adapter"])
        inputs = public["inputs"]
        rec.update(
            reg,
            scope=public["scope"],
            ticket_id=ticket.stem,
            contract=ctx,
            expected=len(inputs),
            run=name,
        )
        data: dict[str, dict[str, list]] = {
            k: dict(values=[])
            if k in comp.GROUPS
            else dict(scores=[], can=[], selected=[])
            for k in components
        }
        excluded: dict[str, Counter] = {k: Counter() for k in components}
        differences: list[dict] = []
        failed: dict[str, dict] = {}
        predictions = []
        for i, item in enumerate(inputs):
            rec["current"] = item["token"]
            row = pad.one(ticket.parent, item, run, "B")
            predictions.append(row)
            path = run / (item["token"] + ".npz")
            with only(path):
                z = arrays(path, row["sha256"])
                for k in components:
                    if k in failed:
                        continue
                    try:
                        collect(
                            k,
                            z,
                            ctx["profile"]["joints"],
                            i,
                            data[k],
                            excluded[k],
                            differences,
                        )
                    except (ValueError, ArithmeticError) as err:
                        failed[k] = dict(
                            location=item["token"],
                            expected="valid component samples",
                            actual=str(err),
                        )
        rec.pop("current")
        index = run / "predictions.json"
        save(index, predictions)
        rec.update(index=sha(index), actual=len(predictions))
        seals = base / "component_seals" / name
        seals.mkdir(parents=True)
        for key in ("impact", "continuable", "stage"):
            rec.pop(key)
        for k in components:
            if k in failed:
                continue
            rec["component"] = k
            folder = run / k
            folder.mkdir()
            try:
                with only(ticket):
                    stacked = {field: np.stack(v) for field, v in data.pop(k).items()}
                    values = summarize(k, stacked, ctx, excluded[k], differences)
                file = folder / "samples.npz"
                np.savez_compressed(file, **stacked)
                receipt = dict(rec, **values, ok=True, samples=sha(file))
                with only(ticket):
                    param = parameter(receipt)
            except (ValueError, ArithmeticError) as err:
                failed[k] = dict(
                    location="training summary",
                    expected="nonempty finite calibration",
                    actual=str(err),
                )
                continue
            save(folder / "parameter.json", param)
            receipt["parameter"] = sha(folder / "parameter.json")
            save(folder / "receipt.json", receipt)
            with (seals / (k + ".ref")).open("x") as f:
                f.write(sha(folder / "receipt.json") + "\n")
        if failed:
            first = next(iter(failed))
            rec.update(
                component=first,
                failures=failed,
                impact=list(failed),
                continuable=[c for c in components if c not in failed],
            )
            raise ValueError(f"{first}: {failed[first]['actual']}")
        return run


def reuse(run, component):
    run = run.absolute()
    base = run.parents[1]
    need(
        run.resolve() == run
        and run.parent.name == "components"
        and base.parent.name == "Verify"
        and run.is_dir(),
        "Expected component run",
    )
    with attempt(run, "atsr-predict") as rec, _serial:
        return verified(run, component, rec)[0]


def verified(run, component, rec):
    """调用方持有 _serial。逐用途验封，不联读其它分界或消融。"""
    need(component in comp.COMPONENTS, "Unexpected component")

    run = run.absolute()
    base = run.parents[1]
    need(
        run.resolve() == run
        and run.parent.name == "components"
        and base.parent.name == "Verify"
        and run.is_dir(),
        "Expected component run",
    )
    rec.update(component=component, run=run.name)
    folder = run / component
    seal = checked_ref(base / "component_seals" / run.name / (component + ".ref"))
    doc = checked_json(folder / "receipt.json", seal)
    need(
        doc["ok"]
        and doc["mode"] == "Verify"
        and doc["component"] == component
        and doc["run"] == run.name,
        "Wrong component seal",
    )
    ticket = base / "public" / (doc["ticket_id"] + ".json")
    public, _ = train.public(ticket, doc)
    compare("component context", doc["contract"], context(public["adapter"]))
    compare("scope", doc["scope"], public["scope"])
    rows = checked_json(run / "predictions.json", doc["index"])
    need(
        len(rows) == doc["actual"] == doc["expected"] == len(public["inputs"]),
        "Incomplete component",
    )
    for row, item in zip(rows, public["inputs"], strict=True):
        rec["current"] = item["token"]
        compare(
            "component member",
            item,
            dict(token=row["token"], sha256=row["observable_sha256"]),
        )
        checked_bytes(run / (item["token"] + ".npz"), row["sha256"])
    rec.pop("current")
    checked_bytes(folder / "samples.npz", doc["samples"])
    param = folder / "parameter.json"
    with only(ticket):
        expected = parameter(doc)
    compare("component parameter", checked_json(param, doc["parameter"]), expected)
    return param, doc, seal
