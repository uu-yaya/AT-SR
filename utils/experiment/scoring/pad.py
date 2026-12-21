"""PAD 单方案与双方案共用验封。先核对所有成员封存和输入，再关联评分真值。"""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from utils.io import need, read, save, sha
from ..inputs import pad
from ..inputs.acceptance import compare
from ..pad_contract import (
    PUBLIC,
    SCHEMA,
    arrays,
    arrays_id,
    attempt,
    checked_bytes,
    checked_json,
    detector,
    public_ticket,
)
from .detection import aggregate_detection_metrics, detection_metrics


def unseal(run, private, record):
    base = run.parent.parent
    need(
        run.parent.name == "runs"
        and run.resolve() == run
        and base.parent.name == "Verify"
        and private == base / "private.json",
        "Wrong PAD run or private binding",
    )
    anchor = (base / "seals" / (run.name + ".ref")).read_text().strip()
    seal = checked_json(run / "predictions_frozen.json", anchor)
    if seal["input_schema"] == pad.pad_scope.BASELINE:
        digest = seal["preparation_sha256"]
        compare(
            "preparation digest", (base / "baseline.ref").read_text().strip(), digest
        )
        registration = checked_json(base / "prepared.json", digest)
        record["preparation_sha256"] = digest
    else:
        registration = read(base / "prepared.json")
    prepared = checked_json(private, registration["private_sha256"])
    compare("preparation version", prepared["implementation"], sha(pad.__file__))
    ticket = base / "public" / prepared["public"]
    compare("ticket registration", ticket.stem, registration["public"])
    spec = prepared["config"]
    pad.validate(spec)
    baseline = spec["schema"] == pad.pad_scope.BASELINE
    schema = pad.pad_scope.BASELINE if baseline else PUBLIC
    if baseline:
        compare(
            "selection version",
            prepared["selection_version"],
            sha(pad.pad_scope.__file__),
        )
        record.update(
            purpose=spec["purpose"],
            selection_version=prepared["selection_version"],
            conditions=spec["conditions"],
        )
    items, digest = public_ticket(ticket, schema=schema)
    compare("run", seal["run"], run.name)
    compare("ticket usage", seal["input_schema"], schema)
    need(not baseline or seal["detector"]["scheme"] == "B", "P2 requires complete PAD")
    compare("detector", seal["detector"], detector(seal["detector"]["scheme"]))
    compare("public ticket", seal["public_sha256"], digest)
    predictions = checked_json(run / "predictions.json", seal["sha256"])
    count = len(items)
    for doc, entry in ((prepared, "atsr-inputs"), (seal, "atsr-predict")):
        need(
            doc["entry"] == entry
            and doc["schema"] == SCHEMA
            and doc["mode"] == "Verify"
            and doc["ok"] is True
            and doc["expected"] == doc["actual"] == count,
            f"Invalid {entry} seal",
        )
    need(count == len(predictions) == len(prepared["members"]), "Member count differs")
    compare(
        "prediction inventory",
        sorted(p.name for p in run.glob("*.npz")),
        sorted(i["token"] + ".npz" for i in items),
    )
    record.update(
        expected=count,
        seal_sha256=anchor,
        public_sha256=digest,
        scope=prepared["scope"],
        private_sha256=registration["private_sha256"],
        run=str(run),
        detector=seal["detector"],
        batch=prepared["batch"],
    )
    return prepared, items, predictions


def verify_missing(public, data, token):
    """仅从已核的可观测输入复原两类掩码。空槽、非有限位置不计缺口。"""
    finite = np.isfinite(public["xy"]).all(-1)
    missing = public["occupied"][None, :, None] & finite & ~public["observed"]
    for field, expected in (("nonfinite", ~finite), ("explicit_missing", missing)):
        actual = data[field]
        need(
            actual.dtype == bool and actual.shape == expected.shape,
            f"Invalid {field} at {token}",
        )
        if not np.array_equal(actual, expected):
            t, p, j = np.argwhere(actual != expected)[0]
            raise ValueError(
                f"Wrong {field} at {token}, frame={t}, slot={p}, joint={j}"
            )


def verify_inputs(run, prepared, items, predictions, root, rows, originals, record):
    for item, info, pred, row in zip(
        items, prepared["members"], predictions, rows, strict=True
    ):
        src = originals[row["source_id"]]
        key = pad.token(row)
        record["current"] = key
        compare("ticket member", item["token"], key)
        compare("prediction member", pred["token"], key)
        compare("observable digest", pred["observable_sha256"], item["sha256"])
        compare(
            "private member",
            info,
            dict(pad.member(row, src), restricted_id=pred["restricted_id"]),
        )
        file = key + ".npz"
        public = arrays(run.parent.parent / "public" / file, item["sha256"])
        expected = arrays_id(pad.visible(root, row, src))
        compare("public input", arrays_id(public), expected)
        compare("consumed input", pred["restricted_id"], expected)
        blob = checked_bytes(run / file, pred["sha256"])
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            verify_missing(public, data, key)
            compare("token", data["token"].item(), key)
            compare("input", data["restricted_id"].item(), expected)
            for field, index in (
                ("persons", "persons"),
                ("source_frames", "frames"),
                ("anchor", "anchor"),
            ):
                compare(field, data[field].tolist(), src[index])
            compare("reject", data["reject"].item(), pred["reject"])
            compare("scheme", data["scheme"].item(), record["detector"]["scheme"])
            compare(
                "joints", data["joints"].tolist(), list(range(public["xy"].shape[2]))
            )
            compare("centres", data["frames"].tolist(), list(range(2, 18)))
            compare("score frames", data["score_frames"].tolist(), list(range(1, 19)))
            for field, channel in (
                ("raw", "xy"),
                ("occupied", "occupied"),
                ("observed", "observed"),
            ):
                need(
                    np.array_equal(data[field], public[channel], equal_nan=True),
                    f"Wrong {field} at {key}",
                )


def truth_arrays(root, row):
    path = root / row["evaluation_only"]
    need(
        path.parent.name == "evaluation_only"
        and path.parent.parent == (root / row["observable"]).parent,
        "Wrong evaluation location",
    )
    data = arrays(path, row["files"]["truth"])
    compare("truth_id", arrays_id(data), row["truth_id"])
    return data


def measure(run, rows, originals, root, predictions, record):
    scores = []
    grouped = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        token = pred["token"]
        record["current"] = token
        path = run / (token + ".npz")
        # 第二遍只解包评分需要的数组，仍校验同一份字节快照。
        with np.load(
            BytesIO(checked_bytes(path, pred["sha256"])), allow_pickle=False
        ) as data:
            src = originals[row["source_id"]]
            truth = truth_arrays(root, row)
            reference = truth["reference_observed"]
            compare("slot observations", reference.sum((0, 2)).tolist(), src["slots"])
            need(
                np.array_equal(
                    data["observed"], reference & ~truth["missing"] & ~data["nonfinite"]
                ),
                "Observed mask differs from registered input",
            )
            metrics = detection_metrics(
                frames=data["frames"],
                detection_domain=data["detection_domain"],
                can=data["can"],
                alarm=data["alarm"],
                reference_observed=reference,
                offset=truth["offset"],
                missing=truth["missing"],
            )
        scores.append(
            dict(pad.member(row, src), reject=pred["reject"], metrics=metrics)
        )
        grouped[(row["condition"], row["draw"], row["seed"])].append(metrics)
    rounds = []
    for (c, d, s), counts in grouped.items():
        metrics = aggregate_detection_metrics(counts)
        rounds.append(
            dict(
                condition=c,
                draw=d,
                seed=s,
                clips=len(counts),
                metrics=metrics,
                undefined={
                    k: "zero_denominator"
                    for k, v in metrics.items()
                    if v["denominator"] == 0
                },
            )
        )
    return scores, rounds


def score(
    run: Path,
    private: Path,
    rescore: bool,
    pair_with: Path | None = None,
    reports=None,
    display_digits=None,
):
    run = run.resolve()
    need(
        run.is_dir()
        and run.parent.name == "runs"
        and run.parent.parent.parent.name == "Verify",
        "Expected a PAD Verify run directory",
    )
    if pair_with is not None:
        from .pad_pair import pair

        return pair(
            run,
            pair_with.resolve(),
            private.absolute(),
            rescore,
            reports,
            display_digits,
        )
    need(not reports and display_digits is None, "PAD reports require --pair-with")
    dest = run.parent.parent / "scores" / run.name
    dest.mkdir(parents=True, exist_ok=True)
    with attempt(dest, "atsr-score") as record:
        record.update(
            rescore=rescore,
            implementation={
                p: sha(Path(__file__).with_name(p)) for p in ("pad.py", "detection.py")
            },
        )
        prepared, items, predictions = unseal(run, private.absolute(), record)
        spec = prepared["config"]
        compare("scope", spec["scope"], prepared["scope"])
        with pad.accepted(spec) as (root, rows, originals, ref):
            compare("P0 reference", prepared["batch"], ref)
            if spec["schema"] == pad.pad_scope.BASELINE:
                record["offsets"] = pad.pad_scope.offsets(rows)
                compare("selection offsets", prepared["offsets"], record["offsets"])
            verify_inputs(
                run, prepared, items, predictions, root, rows, originals, record
            )
            scores, rounds = measure(run, rows, originals, root, predictions, record)
            if spec["schema"] == pad.pad_scope.BASELINE:
                for r in rounds:
                    r["reported"] = {
                        k: v["value"]
                        for k, v in r["metrics"].items()
                        if r["condition"] != "C0" or k in ("cov", "uar")
                    }
        record.pop("current")
        file = dest / (uuid4().hex + ".json")
        save(
            file,
            dict(record, ok=True, actual=len(scores), members=scores, rounds=rounds),
        )
        return file
