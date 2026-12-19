"""Verify only. Follow the reviewed validation receipt back to the original training data."""

from hashlib import sha256
import json
from pathlib import Path

import yaml

from utils.io import need, sha
from utils.readers.anatomy import joint_names
from utils.readers.registry import (
    b2_registration,
    check_b2_inventory,
    partition_validator,
    training_validator,
)
from . import feasibility, training, weight_review
from .acceptance import compare
from .build import fingerprint
from .manifests import OFFSETS


def weighted(conditions):
    return bool(set(conditions) & (OFFSETS - {"C13"}))


def pinned(path, expected):
    raw = path.read_bytes()
    compare(f"B2 {path}", sha256(raw).hexdigest(), expected)
    return json.loads(raw)


def registered(ref, expected, stage, state):
    receipt = pinned(ref, expected)
    compare("B2 receipt", ref.stem, fingerprint(receipt))
    path = Path(receipt["artifact"])
    body = pinned(path, receipt["sha256"])
    compare("B2 artifact", path.stem, fingerprint(body))
    need(
        receipt["ok"] is True
        and path.parent.name == stage
        and body["ok"] is True
        and body["mode"] == "Verify"
        and body["synthetic"] is False
        and body["formal"] is False
        and body["state"] == state,
        f"Invalid B2 {stage} origin or state",
    )
    return receipt, body


def checked_choice(evidence, selected, names):
    key = selected["level"]
    levels = [r for r in evidence["levels"] if r["level"] == key]
    choices = [r for r in evidence["choices"] if r["level"] == key]
    need(len(levels) == len(choices) == 1, "Ambiguous B2 estimate")
    compare("full training estimate", choices[0], feasibility.choice(levels[0], names))
    compare("frozen weights", selected, choices[0])
    return selected


def check_sources(source, dataset, receipt, body, split, adapter):
    inventory = check_b2_inventory(adapter, source, split)
    options = receipt["experiment"]["p0"]
    table = Path(options["table21_receipt"])
    compare(f"{split} table 21", sha(table), receipt["dependencies"]["table21_receipt"])
    root, rows, expected = training.human_records(source, table, dataset, split)
    data, records, names, _ = training.collect(
        source, root, rows, training_validator(adapter)
    )
    partition_validator(adapter)(source, split, data, records, names)
    compare(f"{split} records", records, body["records"])
    compare(f"{split} videos", sorted(data), body["videos"])
    compare(f"{split} clips", len(records), body["clips"])
    compare(f"{split} centers", sum(r["count"] for r in records), expected)
    return data, inventory


def verified(source, dataset, validation_ref):
    """A new generation uses the approved historical producer, never its own new digest."""
    from .research import code_context

    need(not source.synthetic, "Real B2 cannot be used on a fixture")
    cfg = yaml.safe_load(dataset.read_bytes())
    adapter = cfg["adapter"]
    file, token = b2_registration(adapter)
    lock = pinned(file, token)
    vr, v = registered(
        validation_ref, lock["validation_receipt_sha256"], "validation", "checked"
    )
    opts = vr["experiment"]["p0"]
    fr, f = registered(
        Path(opts["freeze_receipt"]),
        vr["dependencies"]["freeze_receipt"],
        "decision",
        "frozen",
    )
    er, e = registered(
        Path(opts["weight_receipt"]),
        vr["dependencies"]["weight_receipt"],
        "weights",
        "awaiting_confirmation",
    )
    compare(
        "same training receipt",
        fr["dependencies"]["weight_receipt"],
        vr["dependencies"]["weight_receipt"],
    )
    compare(
        "decision evidence reference",
        fr["experiment"]["p0"]["weight_receipt"],
        opts["weight_receipt"],
    )
    compare("freeze digest", v["freeze_sha256"], fr["sha256"])
    # These two files acquired input routing after the reviewed generation. Validate
    # them against the independent release inventory, all other files against disk.
    context = dict(
        code_context(source, cfg, dataset), implementation=lock["research_sha256"]
    )
    generator = training.generator(training_validator(adapter))
    generator["selection.py"] = lock["selection_sha256"]
    compare("B2 generator", e["generator"], generator)
    for receipt, body, split in (
        (vr, v, "validation"),
        (fr, f, "train"),
        (er, e, "train"),
    ):
        compare("B2 dataset", receipt["dataset"], cfg)
        compare("B2 split", receipt["experiment"]["p0"]["splits"], [split])
        compare(
            "B2 configuration", sha(receipt["command"][2]), receipt["config_sha256"]
        )
        for k, expected in context.items():
            compare("B2 " + k, body[k], expected)
        if body is not e:
            compare("weight review", body["review_code"], sha(weight_review.__file__))
            compare("training evidence", body["evidence_sha256"], er["sha256"])
    decision = Path(fr["experiment"]["p0"]["decision"]).read_bytes()
    compare("decision bytes", decision, f["decision_source"].encode())
    compare(
        "decision SHA", sha256(decision).hexdigest(), fr["dependencies"]["decision"]
    )
    compare("decision SHA", f["decision_sha256"], fr["dependencies"]["decision"])
    compare("decision document", json.loads(decision), f["decision"])
    checked = weight_review.decide(e, er["sha256"], f["decision"])
    compare("confirmed choice", checked["frozen"], f["frozen"])
    choice = checked_choice(e, f["frozen"], joint_names(cfg))
    compare("training id", fingerprint(e["training"]["records"]), e["training_id"])
    compare("training roster", source.registry_sha, e["training"]["registry"])
    compare(
        "training table",
        fr["dependencies"]["table21_receipt"],
        er["dependencies"]["table21_receipt"],
    )
    tail = e["figure14"]
    root = Path(er["artifact"]).parents[2]
    detail = (root / tail["detail"]).resolve()
    need(detail.is_relative_to(root), "Figure 14 path outside registration")
    compare("figure 14", sha(detail), tail["sha256"])
    _, inventory = check_sources(source, dataset, er, e["training"], "train", adapter)
    validation, checked_inventory = check_sources(
        source, dataset, vr, v, "validation", adapter
    )
    compare("B2 inventory implementation", inventory, checked_inventory)
    for key in ("threshold", "joints", "weights_id"):
        compare(key, v[key], choice[key])
    compare(
        "fixed threshold",
        weight_review.fixed_statistics(validation, choice),
        v["table25a"],
    )
    proof = dict(
        registration=token,
        inventory_sha256=inventory,
        validation_receipt=lock["validation_receipt_sha256"],
        validation=vr["sha256"],
        decision=fr["dependencies"]["decision"],
        freeze=fr["sha256"],
        evidence=er["sha256"],
        weights_id=choice["weights_id"],
        training_id=e["training_id"],
        producer=lock["evidence_commit"],
        review=lock["review_commit"],
    )
    return (
        dict(
            weight_version=choice["weights_id"],
            weight_sha256=fr["sha256"],
            weights=choice["weights"],
        ),
        proof,
        Path(fr["artifact"]),
    )
