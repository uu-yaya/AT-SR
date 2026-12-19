"""B2 只登记人工明确指定的全量估计。验证端不参与选择。"""

from datetime import datetime
from hashlib import sha256
import json
import yaml
from pathlib import Path

from utils.io import read, sha
from utils.readers.registry import partition_validator, training_validator
from .build import fingerprint
from . import training, weight_evidence
from .research import code_context


def reference(ref, stage, source, dataset):
    context = code_context(source, yaml.safe_load(dataset.read_bytes()), dataset)
    receipt = read(ref)
    path = Path(receipt["artifact"])
    body = read(path)
    if (
        ref.stem != fingerprint(receipt)
        or not receipt["ok"]
        or sha(path) != receipt["sha256"]
        or path.parent.name != stage
        or fingerprint(body) != path.stem
        or not body["ok"]
        or body["mode"] != "Verify"
        or body["synthetic"] != source.synthetic
        or any(body.get(k) != v for k, v in context.items())
    ):
        raise ValueError(f"Unverified {stage} receipt")
    if stage == "decision" and body["state"] == "frozen":
        original = body["decision_source"].encode("utf-8")
        if (
            sha256(original).hexdigest() != receipt["dependencies"]["decision"]
            or body["decision_sha256"] != receipt["dependencies"]["decision"]
            or fingerprint(json.loads(original)) != fingerprint(body["decision"])
        ):
            raise ValueError("Submitted decision does not match the frozen record")
    return body, receipt["sha256"]


def decide(evidence, digest, doc):
    choices = evidence["choices"]
    result = dict(
        ok=True,
        synthetic=evidence["synthetic"],
        evidence_sha256=digest,
        state="awaiting_confirmation" if choices else "paused_undefined",
    )
    if doc is None:
        return result
    common = {"action", "synthetic", "evidence_sha256", "reviewer", "time", "review"}
    if (
        doc["synthetic"] is not evidence["synthetic"]
        or doc["evidence_sha256"] != digest
        or doc["action"] not in {"pause", "confirm"}
    ):
        raise ValueError("Decision does not match the evidence")
    fields = {"reviewer", "time", "review"}
    result["decision"] = doc
    if doc["action"] == "pause":
        if set(doc) != common | {"videos", "joints"}:
            raise ValueError("Record affected videos and joints")
        for values, valid in (
            (doc["videos"], evidence["training"]["videos"]),
            (doc["joints"], range(len(evidence["training"]["joints"]))),
        ):
            if (
                not isinstance(values, list)
                or not values
                or any(type(v) is not int or v not in valid for v in values)
            ):
                raise ValueError("Invalid pause scope")
        result["state"] = "paused"
    else:
        chosen = doc["choice"]
        if fingerprint(chosen) not in {fingerprint(c) for c in choices}:
            raise ValueError("Expected an exact, defined full training estimate")
        fields.update({"priority", "tradeoff", "alternatives", "limitations"})
        if weight_evidence.LEVELS.index(chosen["level"]) > weight_evidence.LEVELS.index(
            "P99.9"
        ):
            fields.add("research_value")
        if set(doc) != common | fields | {"choice"}:
            raise ValueError("Incomplete or unsupported decision fields")
        result.update(state="frozen", frozen=chosen)
    if (
        any(not isinstance(doc[k], str) or not doc[k].strip() for k in fields)
        or datetime.fromisoformat(doc["time"]).tzinfo is None
    ):
        raise ValueError("Incomplete reviewer, timestamp or justification")
    return result


def review(source, options, directory, dataset, artifacts, stage):
    evidence, digest = reference(
        directory / options["weight_receipt"], "weights", source, dataset
    )
    train = evidence["training"]
    check = partition_validator(source.exp.cfg["adapter"])
    check(source, "train", train["videos"], train["records"], train["joints"])
    detail = evidence["figure14"]
    tail = artifacts / detail["detail"]
    if (
        not tail.resolve().is_relative_to(artifacts)
        or sha(tail) != detail["sha256"]
        or evidence["generator"]
        != training.generator(training_validator(source.exp.cfg["adapter"]))
        or evidence["training_id"] != fingerprint(train["records"])
    ):
        raise ValueError("Evidence generator, sources or figure 14 changed")
    expected = {(v, j) for v in train["videos"] for j in weight_evidence.LEVELS}
    loo = evidence["leave_one_out"]
    if (
        train["registry"] != source.registry_sha
        or len(loo) != len(expected)
        or {(r["excluded"], r["level"]) for r in loo} != expected
    ):
        raise ValueError("Training data or leave-one-out coverage differs")
    table = directory / options["table21_receipt"]
    if stage == "decision":
        verified = training.prepare_evidence(
            source, table, dataset, artifacts / "Verify" / "weights", artifacts
        )
        if any(fingerprint(evidence[k]) != fingerprint(v) for k, v in verified.items()):
            raise ValueError("Regenerate the training evidence before confirming")
        if "decision" in options:
            submitted = (directory / options["decision"]).read_bytes()
            doc = json.loads(submitted)
            if not isinstance(doc, dict):
                raise ValueError("A decision file must contain one object")
            output = decide(evidence, digest, doc)
            output.update(
                decision_source=submitted.decode("utf-8"),
                decision_sha256=sha256(submitted).hexdigest(),
            )
        else:
            output = decide(evidence, digest, None)
    else:
        output = validate(
            source,
            table,
            dataset,
            directory / options["freeze_receipt"],
            evidence,
            digest,
            check,
        )
    output["review_code"] = sha(Path(__file__))
    return output


def fixed_statistics(data, frozen):
    """表 25(a) 只用冻结的数值阈值。验证频率不参与归一化估权。"""
    columns = list(zip(*data.values(), strict=True))
    counts = [sum(len(a) for a in group) for group in columns]
    exceed = [
        sum(int((a > frozen["threshold"]).sum()) for a in group) for group in columns
    ]
    n, total = sum(counts), sum(exceed)
    frequencies = [c / m if m else None for c, m in zip(exceed, counts)]
    return dict(
        n=n,
        total=total,
        counts=counts,
        exceed=exceed,
        overall=total / n if n else None,
        frequencies=frequencies,
        composition=[c / total if total else None for c in exceed],
        change_pp=[
            100 * (v - t) if v is not None else None
            for v, t in zip(frequencies, frozen["frequencies"], strict=True)
        ],
    )


def validate(source, table, dataset, ref, evidence, digest, check):
    frozen, freeze_digest = reference(ref, "decision", source, dataset)
    if (
        frozen["state"] != "frozen"
        or frozen["review_code"] != sha(Path(__file__))
        or frozen["evidence_sha256"] != digest
    ):
        raise ValueError("Missing or stale B2 confirmation")
    verified = decide(evidence, digest, frozen["decision"])
    if verified.get("frozen") != frozen["frozen"]:
        raise ValueError("Confirmation differs from the registered weights")
    chosen = frozen["frozen"]
    root, rows, expected = training.human_records(source, table, dataset, "validation")
    data, records, names, _ = training.collect(
        source, root, rows, training_validator(source.exp.cfg["adapter"])
    )
    check(source, "validation", data, records, names)
    stats = fixed_statistics(data, chosen)
    if (
        stats["n"] != expected
        or chosen["joints"] != list(names)
        or sha(read(ref)["artifact"]) != freeze_digest
    ):
        raise ValueError("Validation mismatch or frozen weights changed")
    return dict(
        ok=True,
        state="checked",
        synthetic=source.synthetic,
        evidence_sha256=digest,
        freeze_sha256=freeze_digest,
        weights_id=chosen["weights_id"],
        threshold=chosen["threshold"],
        joints=list(names),
        videos=sorted(data),
        clips=len(records),
        records=records,
        table25a=stats,
    )
