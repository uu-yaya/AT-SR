"""P3 的补充 PAD 准备。只接收 P0 已登记合成 C7，沿用 P0 共享锁及独立基准。"""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
import yaml

from utils.io import need, read, save, sha
from utils.readers.registry import audit_factory
from ..pad_contract import ROOT, arrays_id, attempt, checked_json, key, detector
from . import pad, batch, sor, sor_stage
from .batch_records import check_members, versions, identity
from .reconstruction import check_identity
from .acceptance import compare
from .build import fingerprint

SCHEMA = "atsr.sor.extra.v1"
RAW = "atsr.sor.restricted.v1"
FIELDS = dict(
    schema=SCHEMA,
    mode="Verify",
    scope="synthetic-Verify",
    split="test",
    purpose="2.2A",
    conditions=["C7"],
)


def implementation(grouped=False):
    versions = {m.__name__: sha(m.__file__) for m in (pad, sor, sor_stage)} | {
        "extra": sha(__file__)
    }
    if grouped:
        versions["joint"] = sha(Path(__file__).with_name("sor_joint.py"))
    return versions


@contextmanager
def accepted(cfg):
    need(
        isinstance(cfg, dict)
        and cfg.keys() == FIELDS.keys() | {"batch_receipt", "batch_sha256"}
        and all(cfg[k] == v for k, v in FIELDS.items()),
        "Invalid supplemental Verify scope",
    )
    ref = Path(cfg["batch_receipt"])
    r = checked_json(ref, cfg["batch_sha256"])
    compare("receipt", fingerprint(r), ref.stem)
    need(
        r["ok"] is True
        and r["scope"] == "synthetic-Verify"
        and r["mode"] == "Verify"
        and r["formal"] is False
        and r["entry"] == "atsr-inputs"
        and r["operation"] in ("verify", "restore")
        and r["state"] == "verified"
        and not r["gates"]["verify_gaps"],
        "Invalid supplemental receipt",
    )
    record = r["batch"]
    path = Path(record["path"])
    root = path.parents[2]
    name = key(record["id"])
    need(
        path == root / "Verify/batches" / (name + ".json") and path.resolve() == path,
        "Invalid batch path",
    )
    with (root / "Verify/recovery.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        compare(
            "registration",
            read(path.with_suffix(".ref")),
            dict(id=name, sha256=record["sha256"]),
        )
        body = checked_json(path, record["sha256"])
        compare("batch", fingerprint(body), name)
        need(
            body["split"] == "test"
            and body["scope"] == cfg["scope"]
            and body["formal"] is False,
            "Invalid batch scope",
        )
        compare("protocol", body["protocol"], r["protocol"])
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
        for doc in (r, body):
            compare("implementation", doc["implementation"], code)
        vs = r["upstream"][0]["versions"]
        compare(
            "sources",
            body["source_versions"],
            {k: vs[k] for k in ("dataset_sha256", "reader", "source_reader_sha256")},
        )
        adapter = vs["reader"]["adapter"]
        matrix = batch.matrix_config(ROOT, audit_factory(adapter))
        src = body["originals"]
        members = sorted((s["split"], s["video"], s["anchor"]) for s in src.values())
        need(
            members
            and all(m[0] == "test" for m in members)
            and len(set(members)) == len(members),
            "Invalid membership",
        )
        plan = batch.scope("test", r["request"]["experiments"], len(members), matrix)
        compare("plan", r["plan"], plan)
        for k in ("independent_replay", "observable", "truth"):
            compare(k, r["checks"][k], plan["expected_records"])
        all_rows = body["inputs"]
        declared = check_members(members, versions(plan["conditions"]), all_rows)
        compare("actual", r["actual"], batch.group_experiments(plan, all_rows))
        scan = r["scan"]
        need(
            not scan["blocked"]
            and not scan["not_checked"]
            and declared.keys() <= {tuple(x) for x in scan["checked"]},
            "Incomplete batch scan",
        )
        rows = [x for x in all_rows if x["condition"] == "C7"]
        check_members(members, versions(["C7"]), rows)
        pad.registration(root, r, {"C7"}, rows)
        pad.check_sparse(root, rows)
        sor.verify_weights(r, adapter)
        for x in rows:
            s = src[x["source_id"]]
            compare("identity", identity(x)[:3], (s["split"], s["video"], s["anchor"]))
            compare("seed", x["seed"], body["protocol"]["seeds"][x["draw"] - 1])
            check_identity(SimpleNamespace(name=s["sample"]), x)
            need(
                x["state"] in {"verified", "verification_only"}
                and x["synthetic"] is True,
                "Invalid C7 row",
            )
        yield root, rows, src, record, matrix, r.get("b2")


def publish(base, rec, ticket):
    name = fingerprint(ticket)
    file = base / "public" / (name + ".json")
    save(file, ticket)
    save(base / "private.json", dict(rec, ok=True, public=name))
    save(
        base / "prepared.json",
        dict(
            public=name,
            private_sha256=sha(base / "private.json"),
            implementation=implementation(ticket["schema"] != RAW),
            detector=detector(),
            schema=ticket["schema"],
        ),
    )
    digest = sha(base / "prepared.json")
    (base / "prepared.ref").write_text(digest + "\n")
    if ticket["schema"] != RAW:
        (base / "stage.ref").write_text(fingerprint(["blce", digest]) + "\n")
    return file


def prepare(experiment: Path):
    cfg = experiment.resolve()
    base = cfg.parent / "workdir/sor-extra/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        raw = cfg.read_bytes()
        spec = yaml.safe_load(raw)
        spec["batch_receipt"] = str((cfg.parent / spec["batch_receipt"]).resolve())
        rec.update(
            schema=SCHEMA,
            config=spec,
            config_sha256=sha256(raw).hexdigest(),
            implementation=implementation(),
        )
        with accepted(spec) as (root, rows, src, ref, _, _):
            sor_stage.bindings(root, rows)
            items = []
            rec.update(batch=ref, members=[], expected=len(rows))
            for row in rows:
                rec["current"] = identity(row)
                member = pad.member(row, src[row["source_id"]])
                obs = pad.visible(root, row, src[row["source_id"]])
                file = folder / (member["token"] + ".npz")
                np.savez_compressed(file, **obs)
                items.append(dict(token=member["token"], sha256=sha(file)))
                rec["members"].append(dict(member, restricted_id=arrays_id(obs)))
            rec.pop("current")
            rec["actual"] = len(items)
            return publish(base, rec, dict(schema=RAW, mode="Verify", inputs=items))
