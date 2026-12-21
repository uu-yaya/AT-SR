"""P4 仅投影已登记的 P0 合成成员，稀疏明细和用途不进入预测输入。"""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import fcntl

import numpy as np

from utils.io import read, need, sha
from utils.readers.registry import audit_factory
from ..pad_contract import ROOT, arrays, arrays_id, checked_json, key
from . import acceptance, batch, batch_records, dependencies, pad, reconstruction
from .acceptance import compare
from .build import fingerprint
from .directions import MULTIPLIERS
from .manifests import content
from .offset_inputs import AMPLITUDES
from .selection import check_weights

ADAPTER = "volleyball_hrnet"
SCHEMA = "atsr.ofmr.verify.v1"
PLAN = "atsr.ofmr.plan.v1"
EXPERIMENTS = ("3.1", "3.2")


def plan(spec):
    need(
        isinstance(spec, dict)
        and spec.get("mode") == "Verify"
        and spec.get("adapter") == ADAPTER,
        "Expected Volleyball Verify",
    )
    keys = {"schema", "mode", "adapter", "experiments", "conditions", "draws"}
    if spec["schema"] == SCHEMA:
        need(
            spec.get("scope") == "synthetic-Verify"
            and spec.get("split") == "test"
            and "batch_receipt" in spec
            and "batch_sha256" in spec,
            "Expected synthetic Verify receipt",
        )
        keys.update(
            ("scope", "split", "batch_receipt", "batch_sha256", "writeback_run")
        )
    need(
        spec["schema"] in (SCHEMA, PLAN) and spec.keys() <= keys, "Invalid OFMR request"
    )
    matrix = batch.matrix_config(ROOT, audit_factory(ADAPTER))

    def groups(name):
        return {f"C{i}" for i in matrix["test"][name]}

    def take(k, default):
        a = spec.get(k, default)
        need(
            isinstance(a, list)
            and a
            and len(set(a)) == len(a)
            and set(a) <= set(default),
            f"Invalid purpose or {k}",
        )
        return a

    names = take("experiments", list(EXPERIMENTS))
    allowed = set().union(*(groups(n) for n in names))
    labels = take("conditions", sorted(allowed))
    draws = take("draws", [1, 2, 3])
    need(
        all(type(d) is int for d in draws)
        and not (labels == ["C0"] and "draws" in spec),
        "Invalid draws",
    )
    items = [
        (c, d)
        for c, d in batch_records.versions(sorted(labels, key=lambda c: int(c[1:])))
        if d is None or d in draws
    ]
    a, b = ({i for i in items if n in names and i[0] in groups(n)} for n in EXPERIMENTS)
    shared = sum(c in groups("2.3") for c, _ in items)
    return dict(
        mode="Verify",
        formal=False,
        split="test",
        matrix=matrix["sha256"],
        experiments=sorted(names),
        requests=[dict(condition=c, draw=d) for c, d in items],
        counts=dict(
            experiment31=len(a),
            experiment32=len(b),
            shared=len(a & b),
            union=len(items),
            p3=shared,
            new=len(items) - shared,
        ),
        clips=matrix["target"]["test"],
        expected_records=len(items) * matrix["target"]["test"],
        special=dict(
            split="validation",
            condition="C14",
            quantitative=0,
            expected_records=3 * matrix["target"]["validation"],
            executed=False,
        ),
    )


def _weights(receipt, sparse, rows):
    if not sparse["off_id"]:
        return
    # 合成权重仅在实际使用偏移清单时复核。独立缺失和 C0 不依赖该文件。
    weights = {}
    ids = {batch_records.identity(r) for r in rows if r.get("off_id")}
    for u in receipt["upstream"]:
        if u["stage"] != "paired" or not ids.intersection(map(tuple, u["checked"])):
            continue
        ref = Path(u["receipt"])
        spec = checked_json(ref, u["sha256"])["experiment"]["p0"]
        path = ref.parents[3] / spec["fixture_weights"]
        for off in sparse["off_id"].values():
            digest = key(off["weight_sha256"])
            if digest not in weights:
                w = checked_json(path, digest)
                w["weights"] = check_weights(w, 17).tolist()
                weights[digest] = w
            compare(
                "frozen fixture weights",
                weights[digest],
                dict(version=off["weight_version"], weights=off["weights"]),
            )
    need(len(weights) == 1, "Expected one verified weight version")


def _select(spec, receipt, root, path, requests):
    ref = receipt["batch"]
    name = key(ref["id"])
    need(
        path == root / "Verify/batches" / (name + ".json")
        and path.resolve() == path
        and path.with_suffix(".ref").resolve() == path.with_suffix(".ref"),
        "Invalid batch location",
    )
    compare(
        "batch registration",
        read(path.with_suffix(".ref")),
        dict(id=name, sha256=ref["sha256"]),
    )
    body = checked_json(path, ref["sha256"])
    compare("batch", fingerprint(body), name)
    compare("scope", body["scope"], spec["scope"])
    compare("split", body["split"], spec["split"])
    compare("formal", body["formal"], False)
    compare("protocol", body["protocol"], receipt["protocol"])
    code = {
        k: sha(Path(__file__).with_name(k))
        for k in (
            "batch.py",
            "batch_evidence.py",
            "batch_records.py",
            "batch_stats.py",
            "build.py",
        )
    }
    for doc in (receipt, body):
        compare("implementation", doc["implementation"], code)
    vs = receipt["upstream"][0]["versions"]
    compare("adapter", vs["reader"]["adapter"], ADAPTER)
    compare(
        "sources",
        body["source_versions"],
        {k: vs[k] for k in ("dataset_sha256", "reader", "source_reader_sha256")},
    )
    src = body["originals"]
    members = sorted((r["split"], r["video"], r["anchor"]) for r in src.values())
    need(
        members and all(s == "test" for s, _, _ in members),
        "Expected synthetic test members",
    )
    matrix = batch.matrix_config(ROOT, audit_factory(ADAPTER))
    expected = batch.scope(
        "test", receipt["request"]["experiments"], len(members), matrix
    )
    compare("plan", receipt["plan"], expected)
    for k in ("independent_replay", "observable", "truth"):
        compare(k, receipt["checks"][k], expected["expected_records"])
    all_rows = body["inputs"]
    declared = batch_records.check_members(
        members, batch_records.versions(expected["conditions"]), all_rows
    )
    compare("actual", receipt["actual"], batch.group_experiments(expected, all_rows))
    scan = receipt["scan"]
    need(
        not scan["blocked"]
        and not scan["not_checked"]
        and declared.keys() <= set(map(tuple, scan["checked"])),
        "Incomplete P0 scan",
    )
    wanted = [(q["condition"], q["draw"]) for q in requests]
    rows = [r for r in all_rows if (r["condition"], r["draw"]) in wanted]
    batch_records.check_members(members, wanted, rows)
    pad.registration(root, receipt, {c for c, _ in wanted}, rows)
    for row in rows:
        original = src[row["source_id"]]
        compare(
            "source",
            batch_records.identity(row)[:3],
            (original["split"], original["video"], original["anchor"]),
        )
        compare(
            "seed",
            row["seed"],
            None if row["draw"] is None else body["protocol"]["seeds"][row["draw"] - 1],
        )
        reconstruction.check_identity(SimpleNamespace(name=original["sample"]), row)
        need(
            row["synthetic"] is True
            and row["state"] in ("verified", "verification_only"),
            "Expected completed synthetic input",
        )
    sparse = acceptance.records(root, rows)
    dependencies.confirm(root, dict(sparse=sparse))
    _weights(receipt, sparse, rows)
    # 复用 P0 的共同筛选、应用掩码、选点与方向交叉核对。
    batch_records.collect(
        [dict(sources=src, inputs=rows, sparse=sparse)], members, wanted
    )
    return rows, src, sparse


@contextmanager
def registered(spec, requests):
    ref = Path(spec["batch_receipt"])
    r = checked_json(ref, spec["batch_sha256"])
    compare("receipt", fingerprint(r), ref.stem)
    need(
        r["ok"] is True
        and r["scope"] == spec["scope"] == "synthetic-Verify"
        and r["mode"] == "Verify"
        and r["formal"] is False
        and r["entry"] == "atsr-inputs"
        and r["operation"] in ("verify", "restore")
        and r["state"] == "verified"
        and not r["gates"]["verify_gaps"],
        "Invalid Verify batch",
    )
    path = Path(r["batch"]["path"])
    root = path.parents[2]
    with (root / "Verify/recovery.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        yield root, r["batch"], *_select(spec, r, root, path, requests)


def observable(root, row, src, sparse):
    path = root / row["observable"]
    need(
        path.is_relative_to(root / "Verify") and "evaluation_only" not in path.parts,
        "Invalid P0 observable",
    )
    x = arrays(path, row["files"]["observable"])
    compare("observable_id", arrays_id(x), row["observable_id"])
    for k in ("persons", "frames", "ball", "occupied"):
        compare(k, content(x[k]), src["fields"][k])
    compare("anchor", x["anchor"].item(), src["anchor"])
    need(
        np.array_equal(x["frames"], np.arange(-10, 10) + src["anchor"])
        and x["persons"].shape == (12,)
        and len(set(x["persons"].tolist())) == 12,
        "Invalid slots or frames",
    )
    c = row["condition"]
    if c in reconstruction.MISSING:
        record = sparse["miss_id"][row["miss_id"]]
        reconstruction.bound(record, row)
        compare("mask", record["purpose"], reconstruction.MISSING[c])
        for m, j, t in record["added"]:
            need(
                not x["observed"][t, m, j] and not x["xy"][t, m, j].any(),
                "Missing observation mismatch",
            )
    if c in AMPLITUDES:
        off = sparse["off_id"][row["off_id"]]
        direction = sparse["direction_id"][row["direction_id"]]
        for d in (off, direction):
            reconstruction.bound(d, row)
            compare("offset group", d["group"], "weighted")
        compare("screening", off["screening"], row["screening"])
        compare("off_id", direction["off_id"], row["off_id"])
        compare("amplitude", row["multiplier"], AMPLITUDES[c])
        for point, item in zip(off["points"], direction["points"], strict=True):
            m, j, t = point
            compare("offset", item["point"], point)
            compare("scale", item["scale"], src["scales"][m])
            landing = item["landings"][MULTIPLIERS.index(AMPLITUDES[c])]
            need(
                x["observed"][t, m, j]
                and item["frame"] == x["frames"][t]
                and np.array_equal(x["xy"][t, m, j], landing),
                "Invalid offset landing",
            )
    values = {k: x[k] for k in pad.VISIBLE | {"ball"}}
    values["occupied"] = np.asarray(src["slots"]) > 0
    return values
