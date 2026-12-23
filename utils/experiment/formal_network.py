"""P6 识别。只有 65 轮核验通过的唯一获选状态可以发布 99 份匿名预测。"""

import argparse
from filelock import FileLock
import gzip
import json
import os
from pathlib import Path
import numpy as np
import torch
from utils.io import now, need, sha, save
from utils.readers.volleyball_roster import CLASSES
from . import formal_predict as p, formal_transfer as t, formal_observed as obs
from .inputs.build import fingerprint
from .pad_contract import checked_json, key
from .scoring.mpgcn_validation import verify_rows
from .cuda_data import _manifest, _inputs

PROOF = "8f9f032a88c4515a150cbea6f4f5443bddbdbe5342900d632e3ef71dfcffad99"
SIZES = [16] * 83 + [9]


def write(path, data):
    if path.exists():
        need(checked_json(path, sha(path)) == data, "Conflicting publication")
    else:
        save(path, data)
        path.chmod(0o400)
    return sha(path)


def config(x, pin):
    audit = checked_json(x / "p5-audit.json", pin)
    base = x / "t4" / t.REAL
    model = base / "inference"
    doc = checked_json(model / "identity.json", audit["identity_sha256"])
    need(
        audit["verified_by"] == sha(Path(t.__file__))
        and audit["model_sha256"] == doc["model_sha256"] == sha(model / "model.pt")
        and doc["epoch"] == audit["epoch"]
        and doc["run_sha256"] == sha(base / "run.json")
        and doc["current_sha256"] == sha(base / "current.json")
        and doc["correct"] == audit["correct"]
        and doc["formal_eligible"] is True
        and doc["contract"]["classes"] == list(CLASSES),
        "Mismatch with T4 review",
    )
    proof = checked_json(x / "network-proof.json", PROOF)
    need(
        proof["source"] == sha(Path(obs.__file__))
        and proof["input_sha256"] == obs.ANCHOR,
        "Invalid input evidence",
    )
    meta = dict(
        mode="Formal",
        transfer=pin,
        identity=audit["identity_sha256"],
        model_state=audit["model_state"],
        model_sha256=audit["model_sha256"],
        proof=PROOF,
        input_index=obs.ANCHOR,
        code={
            Path(k).name: sha(Path(k))
            for k in (__file__, p.__file__, obs.__file__, t.__file__)
        },
        classes=list(CLASSES),
    )
    return meta, proof["entries"], doc, base, audit["fold"]


def init(base, meta):
    net, record = p.restore(base / "inference", meta["identity"], meta["model_state"])
    need(record["state"] == meta["model_state"], "Frozen state mismatch")
    return net, record


def certify(x, base, fold, doc, meta, net, stamp):
    bundle = x / "train-input/bundle"
    val = _manifest(bundle, t.MANIFEST)["validation"]
    tokens, values = _inputs(bundle, "validation", val)
    with p.only(bundle / "manifest.json"):
        output = p.run(net, tokens, values)
    need(
        output["inputs"] == val["clean_ref"]
        and len(output["physical_input"]) == 49
        and p.snapshot(net) == stamp,
        "Validation mismatch",
    )
    frozen = checked_json(base / fold / "validation.json", doc["validation_sha256"])
    need(
        [r["member"] for r in frozen["rows"]] == tokens and len(tokens) == 773,
        "Wrong validation order",
    )
    a, b = [
        np.asarray([r["scores"] for r in q["rows"]], dtype=float)
        for q in (frozen, output)
    ]
    diff = np.abs(a - b)
    changed = np.flatnonzero(a.argmax(1) != b.argmax(1)).tolist()
    cert = dict(
        origin=meta,
        stamp=stamp,
        device=p.settings(),
        count=773,
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        different_predictions=changed,
        reference=doc["validation_sha256"],
        validation=output,
    )
    need(
        not changed,
        f"Validation class differs for {len(changed)} cases. Review cross-device precision.",
    )
    return cert


def validate_piece(item, meta, context, src, evidence):
    need(
        set(item)
        == {
            "origin",
            "validation",
            "source",
            "rows",
            "physical_input",
            "inputs",
            "sizes",
            "padded_tail",
        }
        and item["origin"] == meta
        and item["validation"] == context
        and item["source"] == fingerprint(src) == evidence["public"]
        and item["sizes"] == SIZES
        and item["physical_input"] == evidence["physical_input"]
        and len(item["physical_input"]) == 84
        and fingerprint(item["inputs"]) == evidence["rows"]
        and len(item["inputs"]) == 1337,
        "Unverified model, inputs or batch layout",
    )
    verify_rows(item, dict(classes=CLASSES, sizes=SIZES), src["tokens"])


def forward_piece(net, stamp, meta, context, src, path, proof):
    need(
        p.snapshot(net) == stamp and stamp["state"] == meta["model_state"],
        "Wrong execution state",
    )
    prediction = p.blind(net, src, path)
    need(p.snapshot(net) == stamp, "Inference mutated frozen model")
    item = dict(
        origin=meta,
        validation=context,
        source=fingerprint(src),
        sizes=SIZES,
        padded_tail=prediction["rows"][-9:],
        **prediction,
    )
    validate_piece(item, meta, context, src, proof)
    return item


def filename(root, name):
    return root / (fingerprint(name) + ".json")


def load_pieces(x, i, meta, entries, context, pins, *, check_inputs=True):
    root = x / "network-output"
    need(
        set(pins) == set(i["allocation"]["all"]) == set(entries),
        "Incomplete prediction matrix",
    )
    output = {}
    decisions = {}
    for name, pin in pins.items():
        src, path = obs.member(x, i, name)
        if check_inputs:
            need(
                path.resolve() == path and sha(path) == src["sha256"],
                "Model input changed",
            )
        item = checked_json(filename(root, name), pin)
        validate_piece(item, meta, context, src, entries[name])
        for k, r in zip(item["inputs"], item["rows"], strict=True):
            need(
                decisions.setdefault(k, r["prediction"]) == r["prediction"],
                "Different classes for identical input",
            )
        output[name] = item["rows"]
    return output


def precision_cases(x, i, pred):
    tiny = []
    for k, pin in i["pins"].items():
        folder = x / "network-input" / k
        seal = checked_json(folder / "seal.json", pin)
        need(sha(folder / "trace.jsonl.gz") == seal["trace"], "Feature trace changed")
        methods = {i["allocation"]["all"][name][0]: name for name in seal["methods"]}
        full = methods["AT-SR"]
        with gzip.open(folder / "trace.jsonl.gz", "rt") as stream:
            for j, (token, line) in enumerate(zip(seal["tokens"], stream, strict=True)):
                r = json.loads(line)
                need(token == r["token"], "Wrong feature order")
                for m, name in methods.items():
                    if (
                        m == "AT-SR"
                        or pred[name][j]["prediction"] == pred[full][j]["prediction"]
                    ):
                        continue
                    detail = r["methods"][m]
                    need(
                        detail["different"],
                        "Inconsistent class without numerical difference",
                    )
                    if detail["changed"] == 0:
                        need(
                            0 < detail["maxdiff"] <= 1e-6,
                            "Bad sub-tolerance discrepancy",
                        )
                        tiny.append(
                            dict(
                                a=name,
                                b=full,
                                index=j,
                                max_difference=detail["maxdiff"],
                            )
                        )
    return tiny


def verify_context(root, context, meta, doc):
    cert = checked_json(root / "validation.json", context)
    rows = cert["validation"]["rows"]
    need(
        cert["origin"] == meta
        and cert["reference"] == doc["validation_sha256"]
        and cert["stamp"]["state"] == meta["model_state"]
        and cert["count"] == len(rows) == 773
        and not cert["different_predictions"],
        "Wrong verification",
    )
    return cert


def check(x, approval, *, check_inputs=True):
    root = x / "network-output"
    ledger = checked_json(root / "final.json", approval)
    i = obs.index(x)
    meta, entries, doc, base, fold = config(x, ledger["origin"]["transfer"])
    context = ledger["validation"]
    cert = verify_context(root, context, meta, doc)
    need(
        meta == ledger["origin"]
        and ledger["pieces"] == 99
        and ledger["members"] == 132363
        and ledger["physical_batches"] == 8316,
        "Wrong final identity",
    )
    pred = load_pieces(
        x, i, meta, entries, context, ledger["pins"], check_inputs=check_inputs
    )
    near = precision_cases(x, i, pred)
    need(
        near == ledger["sub_tolerance"]
        and len(ledger["reviews"]) == (2 if near else 0),
        "Absent precision review",
    )
    for j, pin in enumerate(ledger["reviews"]):
        check_review(root, j, pin, context, near, pred)
    return ledger, pred, cert


def check_review(root, j, pin, context, near, pred):
    review = checked_json(root / f"cold-{j}.json", pin)
    need(
        review["restart"] == j
        and review["validation"] == context
        and review["cases"] == near
        and review["reproduced"]
        == {k: fingerprint(pred[k]) for r in near for k in (r["a"], r["b"])},
        "Incomplete cold verification",
    )


def run(x, transfer, resume):
    root = x / "network-output"
    root.mkdir(exist_ok=True)
    with FileLock(root / "exclusive.lock", timeout=0):
        if (root / "final.json").exists():
            need(
                resume is not None
                and checked_json(root / "final.json", resume)["origin"]["transfer"]
                == transfer,
                "Provide registered final pin",
            )
            check(x, resume)
            print("verified hot cache", resume, "zero new calls")
            return
        i = obs.index(x)
        meta, entries, doc, base, fold = config(x, transfer)
        device = p.settings()
        net, stamp = init(base, meta)
        log = root / "checkpoint.json"
        if resume:
            r = checked_json(log, resume)
            need(r["origin"] == meta, "Wrong run")
            context = r["validation"]
            cert = verify_context(root, context, meta, doc)
            need(
                cert["device"] == device and stamp == cert["stamp"],
                "Device or model changed",
            )
            pins = r["pins"]
        else:
            need(not log.exists(), "Registered checkpoint required for resume")
            cert = certify(x, base, fold, doc, meta, net, stamp)
            context = write(root / "validation.json", cert)
            print(
                "Validation",
                now(),
                context,
                cert["max_abs"],
                cert["mean_abs"],
                flush=True,
            )
            pins = {}
        order = list(
            dict.fromkeys(list(i["allocation"]["4.4"]) + list(i["allocation"]["4.5"]))
        )
        need(set(pins) == set(order[: len(pins)]), "Not a committed prefix")
        for name in order:
            dest = filename(root, name)
            pub, path = obs.member(x, i, name)
            if name in pins:
                validate_piece(
                    checked_json(dest, pins[name]), meta, context, pub, entries[name]
                )
                need(sha(path) == pub["sha256"], "Input changed since interruption")
                continue
            need(not dest.exists(), "Uncommitted file present")
            item = forward_piece(net, stamp, meta, context, pub, path, entries[name])
            pins[name] = write(dest, item)
            save(log, dict(origin=meta, validation=context, pins=pins))
            print(now(), len(pins), name, sha(log), flush=True)
        pred = load_pieces(x, i, meta, entries, context, pins)
        near = precision_cases(x, i, pred)
        reviews = []
        if near:
            del net
            torch.mps.empty_cache()
            names = sorted({k for r in near for k in (r["a"], r["b"])})
            for j in range(2):
                cold, seal = init(base, meta)
                need(seal == stamp, "Mismatched restart")
                repeated = {}
                for k in names:
                    pub, path = obs.member(x, i, k)
                    r = forward_piece(cold, stamp, meta, context, pub, path, entries[k])
                    need(r["rows"] == pred[k], "Non-reproducible scores")
                    repeated[k] = fingerprint(r["rows"])
                del cold
                torch.mps.empty_cache()
                reviews.append(
                    write(
                        root / f"cold-{j}.json",
                        dict(
                            restart=j,
                            validation=context,
                            cases=near,
                            reproduced=repeated,
                        ),
                    )
                )
                check_review(root, j, reviews[-1], context, near, pred)
        ledger = dict(
            time=now(),
            origin=meta,
            validation=context,
            pins=pins,
            pieces=len(pins),
            members=sum(map(len, pred.values())),
            physical_batches=84 * len(pins),
            sub_tolerance=near,
            reviews=reviews,
        )
        pin = write(root / "final.json", ledger)
        print("P6 seal", pin, len(near), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("p5_pin")
    parser.add_argument("--resume")
    arg = parser.parse_args()
    os.umask(0o077)
    run(arg.root.resolve(), key(arg.p5_pin), arg.resume)
