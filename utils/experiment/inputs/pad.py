"""只读已经通过 P0 独立回放的登记。预测票据没有生成和评价路径。"""

import fcntl
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import yaml

from atsr.observations import observed_coordinates
from utils.io import need, read, save, sha
from utils.readers.registry import audit_factory

from ..pad_contract import (
    PUBLIC,
    ROOT,
    SCHEMA,
    VISIBLE,
    arrays,
    arrays_id,
    attempt,
    checked_json,
    key,
)
from . import acceptance, batch, dependencies, pad_scope
from .acceptance import compare
from .batch_records import check_members, identity, versions
from .build import fingerprint
from .reconstruction import check_identity


def registration(root, receipt, requested, rows):
    """按现行登记检查同版基准，逐项比对本次使用的成员。无须打开原包或重抽。"""
    folder = root / "Verify/accepted"
    active = acceptance.consumers(folder, active=True)
    known: dict[str, dict] = {}
    for item in receipt["upstream"]:
        need(not item["blocked"] and not item["errors"], "Blocked upstream")
        if item["special"] or not any(k[3] in requested for k in item["checked"]):
            continue
        ref = Path(item["receipt"])
        gen = checked_json(ref, item["sha256"])
        compare("generation receipt", ref.stem, fingerprint(gen))
        link = acceptance.local_reference(folder, item["acceptance"])
        binding = key(link["binding"])
        proof = root / "Verify/generations" / (UUID(hex=gen["run_id"]).hex + ".json")
        compare(
            "registered generation",
            read(proof),
            dict(receipt=ref.stem, binding=binding),
        )
        compare(
            "original registration",
            acceptance.local_reference(folder, gen["acceptance"]),
            link,
        )
        compare(
            "current registration",
            acceptance.local_reference(folder, read(folder / (binding + ".ref"))),
            link,
        )
        need(gen["ok"] is True and binding in active, "Inactive P0 generation")
        compare("registered summary", active[binding]["sha256"], link["sha256"])
        # 基准可能含数 GB 稀疏记录，只核完整文件指纹，成员直接取独立使用方索引。
        compare("acceptance digest", sha(link["path"]), link["sha256"])
        compare("verifier", item["verifier"], acceptance.verifier_version())
        opts = gen["experiment"]["p0"]
        compare("generation split", opts["splits"], [receipt["plan"]["split"]])
        compare("generation mode", opts["mode"], "Verify")
        for k in ("dataset_sha256", "reader", "source_reader_sha256"):
            compare(
                "source version " + k,
                item["versions"][k],
                receipt["upstream"][0]["versions"][k],
            )
        compare(
            "generation source",
            bool({"fixture", "observations"} & opts.keys()),
            receipt["scope"] == "synthetic-Verify",
        )
        conditions = requested.intersection(opts["conditions"])
        rng = item["versions"]["protocol"]
        if conditions == {"C0"}:
            compare("protocol version", rng["version"], receipt["protocol"]["version"])
        else:
            compare("protocol", rng, receipt["protocol"])
        dependencies.check_protocol(
            root,
            dict(
                scope=receipt["scope"], stage=item["stage"], versions=item["versions"]
            ),
            conditions,
        )
        checked = {tuple(k) for k in item["checked"]}
        for row in active[binding]["rows"]:
            if row["condition"] in conditions and identity(row) in checked:
                compare("same input", row, known.setdefault(row["input_id"], row))
    for row in rows:
        expected = known.get(row["input_id"])
        if not expected:
            raise ValueError(f"Unregistered member {identity(row)}")
        compare("registered member", {k: row[k] for k in expected}, expected)


def check_sparse(root, rows):
    """基准索引已绑定各清单身份。按本次成员分组复核工作文件，不加载整批稀疏快照。"""
    checked = set()
    for row in rows:
        if row["condition"] == "C0":
            continue
        ids = (
            key(row["off_id"]),
            key(row["direction_id"]),
            row.get("miss_id"),
            tuple(row["screening"]),
        )
        if ids in checked:
            continue
        try:
            # P0 依据含有序 points 的全文复算键，同时检查筛选掩码与实际缺失清单。
            acceptance.records(root, [row])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Sparse record {identity(row)} off_id={ids[0]} direction_id={ids[1]}: {exc}"
            ) from exc
        checked.add(ids)


def validate(spec):
    baseline = isinstance(spec, dict) and spec.get("schema") == pad_scope.BASELINE
    extra = {"purpose"} if baseline else set()
    if baseline and "draws" in spec:
        extra.add("draws")
    need(
        isinstance(spec, dict)
        and set(spec)
        == extra
        | {
            "mode",
            "schema",
            "scope",
            "split",
            "conditions",
            "batch_receipt",
            "batch_sha256",
        }
        and spec["mode"] == "Verify"
        and (baseline or spec["schema"] == SCHEMA),
        "Expected PAD Verify configuration",
    )
    requested = spec["conditions"]
    need(
        isinstance(requested, list)
        and requested
        and len(set(requested)) == len(requested),
        "Empty or duplicate condition",
    )
    pad_scope.validate(spec)
    if spec["scope"] == "registered-Verify":
        need(
            spec["split"] == "validation", "Real PAD Verify is restricted to validation"
        )
    else:
        need(
            spec["scope"] == "synthetic-Verify"
            and spec["split"] in ("test", "validation"),
            "Unsupported Verify scope",
        )


def verify_batch(spec, receipt, root, path):
    plan, split = receipt["plan"], spec["split"]
    ref = receipt["batch"]
    name = key(ref["id"])
    need(
        path == root / "Verify/batches" / (name + ".json"),
        "Unexpected Verify batch path",
    )
    compare(
        "batch registration",
        read(path.with_suffix(".ref")),
        dict(id=name, sha256=ref["sha256"]),
    )
    body = checked_json(path, ref["sha256"])
    compare("batch identity", fingerprint(body), name)
    compare("scope", body["scope"], spec["scope"])
    compare("split", body["split"], split)
    compare("formal", body["formal"], False)
    compare("protocol", body["protocol"], receipt["protocol"])
    code = {
        p: sha(Path(__file__).with_name(p))
        for p in (
            "batch.py",
            "batch_evidence.py",
            "batch_records.py",
            "batch_stats.py",
            "build.py",
        )
    }
    compare("batch implementation", body["implementation"], code)
    compare("receipt implementation", receipt["implementation"], code)
    compare(
        "source versions",
        body["source_versions"],
        {
            k: receipt["upstream"][0]["versions"][k]
            for k in ("dataset_sha256", "reader", "source_reader_sha256")
        },
    )
    adapter = audit_factory(body["source_versions"]["reader"]["adapter"])
    matrix = batch.matrix_config(ROOT, adapter)
    originals = body["originals"]
    members = sorted((r["split"], r["video"], r["anchor"]) for r in originals.values())
    need(members and all(m[0] == split for m in members), "Invalid source split")
    compare(
        "plan",
        plan,
        batch.scope(split, receipt["request"]["experiments"], len(members), matrix),
    )
    requested = set(spec["conditions"])
    pad_scope.restrict(spec, matrix, plan["conditions"])
    synthetic = spec["scope"] == "synthetic-Verify"
    if not synthetic:
        compare("registered clips", len(members), plan["protocol_clips"])
    n = plan["expected_records"]
    for k in ("independent_replay", "observable", "truth"):
        compare(k, receipt["checks"][k], n)
    rows = body["inputs"]
    declared = check_members(members, versions(plan["conditions"]), rows)
    compare("actual", receipt["actual"], batch.group_experiments(plan, rows))
    scan = receipt["scan"]
    need(
        not scan["blocked"]
        and not scan["not_checked"]
        and declared.keys() <= {tuple(k) for k in scan["checked"]},
        "Incomplete P0 scan",
    )
    wanted = pad_scope.selected(spec, versions(requested))
    selected = [r for r in rows if (r["condition"], r["draw"]) in wanted]
    check_members(members, wanted, selected)
    registration(root, receipt, requested, selected)
    if spec["schema"] == pad_scope.BASELINE:
        check_sparse(root, selected)
    for row in selected:
        src = originals[row["source_id"]]
        compare(
            "source", identity(row)[:3], (src["split"], src["video"], src["anchor"])
        )
        compare("synthetic", row["synthetic"], synthetic)
        compare(
            "seed",
            row["seed"],
            None
            if row["condition"] == "C0"
            else body["protocol"]["seeds"][row["draw"] - 1],
        )
        check_identity(SimpleNamespace(name=src["sample"]), row)
        need(row["state"] in {"verified", "verification_only"}, "Pending P0 member")
    return selected, originals


@contextmanager
def accepted(spec):
    validate(spec)
    ref = Path(spec["batch_receipt"])
    receipt = checked_json(ref, spec["batch_sha256"])
    compare("P0 receipt", ref.stem, fingerprint(receipt))
    compare("split", receipt["plan"]["split"], spec["split"])
    compare("scope", receipt["scope"], spec["scope"])
    need(
        receipt["ok"] is True
        and receipt["entry"] == "atsr-inputs"
        and receipt["mode"] == "Verify"
        and receipt["formal"] is False
        and receipt["state"] == "verified"
        and receipt["operation"] in ("verify", "restore")
        and not receipt["gates"]["verify_gaps"],
        "Unverified P0 receipt",
    )
    path = Path(receipt["batch"]["path"])
    root = path.parents[2]
    # 与 P0 恢复写锁互斥。只读打开原锁，避免重写或创建任何 P0 文件。
    with (root / "Verify/recovery.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        rows, originals = verify_batch(spec, receipt, root, path)
        yield root, rows, originals, receipt["batch"]


def token(row):
    return fingerprint([identity(row), row["input_id"], row["observable_id"]])


def member(row, src):
    return dict(
        token=token(row),
        sample=src["sample"],
        **{
            k: row[k]
            for k in (
                "split",
                "video",
                "anchor",
                "condition",
                "draw",
                "seed",
                "source_id",
                "input_id",
                "observable_id",
                "truth_id",
            )
        },
    )


def visible(root, row, src):
    path = root / row["observable"]
    need(
        path.is_relative_to(root / "Verify") and "evaluation_only" not in path.parts,
        "Invalid observable path",
    )
    obs = arrays(path, row["files"]["observable"])
    compare("observable_id", arrays_id(obs), row["observable_id"])
    for k in ("anchor", "frames", "persons", "occupied"):
        compare(k, obs[k].tolist(), src[k])
    selected = {k: obs[k] for k in sorted(VISIBLE)}
    selected["xy"] = observed_coordinates(obs["xy"], obs["observed"])
    # 依据扰动前 20 帧分类，保留因扰动失去最后一个有效点的有观测槽。
    selected["occupied"] = np.asarray(src["slots"]) > 0
    return selected


def prepare(config):
    config = config.resolve()
    base = config.parent / "workdir/pad/Verify" / uuid4().hex
    public = base / "public"
    public.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as receipt:
        raw = config.read_bytes()
        receipt.update(
            config_sha256=sha256(raw).hexdigest(), implementation=sha(__file__)
        )
        spec = yaml.safe_load(raw)
        if isinstance(spec, dict) and spec.get("schema") == pad_scope.PLAN:
            target = base / "plan.json"
            save(target, dict(receipt, ok=True, config=spec, **pad_scope.plan(spec)))
            return target
        validate(spec)
        spec["batch_receipt"] = str((config.parent / spec["batch_receipt"]).resolve())
        receipt.update(config=spec, scope=spec["scope"])
        with accepted(spec) as (root, rows, originals, batch_ref):
            items, members = [], []
            receipt.update(expected=len(rows), batch=batch_ref)
            if spec["schema"] == pad_scope.BASELINE:
                receipt["offsets"] = pad_scope.offsets(rows)
            for row in rows:
                receipt["current"] = identity(row)
                src = originals[row["source_id"]]
                info = member(row, src)
                target = public / (info["token"] + ".npz")
                obs = visible(root, row, src)
                np.savez_compressed(target, **obs)
                items.append(dict(token=info["token"], sha256=sha(target)))
                members.append(dict(info, restricted_id=arrays_id(obs)))
        receipt.pop("current")
        ticket = dict(schema=PUBLIC, mode="Verify", inputs=items)
        if spec["schema"] == pad_scope.BASELINE:
            ticket["schema"] = pad_scope.BASELINE
            receipt["selection_version"] = sha(pad_scope.__file__)
        path = public / (fingerprint(ticket) + ".json")
        save(
            base / "private.json",
            dict(
                receipt, ok=True, members=members, actual=len(items), public=path.name
            ),
        )
        binding = dict(
            private_sha256=sha(base / "private.json"), public=fingerprint(ticket)
        )
        if spec.get("purpose") in ("P2-check", "1.2", "1.3A", "1.3B"):
            binding["permission"] = pad_scope.permission(spec, binding["public"])
        save(base / "prepared.json", binding)
        save(path, ticket)
        if spec["schema"] == pad_scope.BASELINE:
            (base / "baseline.ref").write_text(sha(base / "prepared.json") + "\n")
        return path
