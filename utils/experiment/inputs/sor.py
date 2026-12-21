"""从已登记的 P0 批次和完整 PAD-G 封存导出匿名组，不重新生成扰动。"""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from utils.io import need, save, sha
from utils.readers.registry import audit_factory, b2_registration
from ..pad_contract import (
    ROOT,
    attempt,
    checked_bytes,
    checked_json,
    checked_ref,
    detector,
)
from ..scoring.pad import unseal, verify_inputs
from . import batch, b2, pad, pad_scope
from .acceptance import compare
from .batch_records import versions
from .build import fingerprint

SCHEMA = "atsr.sor.verify.v1"
PUBLIC = "atsr.sor.public.v1"
PLAN = "atsr.sor.plan.v1"
TEST = ("2.1", "2.2A", "2.2B", "2.3A1", "2.3B", "2.3C")
VALIDATION = ("2.3A2",)


def plan(adapter):
    matrix = batch.matrix_config(ROOT, audit_factory(adapter))

    def group(split, names):
        return batch.scope(split, list(names), matrix["target"][split], matrix)

    plans = {}
    overlap = {}
    for split, names, previous in (
        ("test", TEST, pad_scope.TEST),
        ("validation", VALIDATION, ("1.3A",)),
    ):
        plans.update({n: group(split, [n]) for n in names})
        plans[split] = group(split, names)
        conditions = plans[split]["conditions"]
        shared = set(group(split, previous)["conditions"])
        overlap[split] = group(split, [c for c in conditions if c in shared])
    return dict(plans=plans, overlap=overlap, formal=False, detection=False)


def selection(spec, matrix):
    fields = {"schema", "mode", "purpose", "split", "scope", "conditions", "pad_run"}
    need(
        set(spec) in (fields, fields | {"draws"})
        and spec["schema"] == SCHEMA
        and spec["mode"] == "Verify",
        "Expected P3 Verify configuration",
    )
    split, scope = spec["split"], spec["scope"]
    need(
        (split == "validation" and scope in ("registered-Verify", "synthetic-Verify"))
        or (split == "test" and scope == "synthetic-Verify"),
        "Real P3 Verify is restricted to validation",
    )
    purpose = spec["purpose"]
    need(
        purpose in (TEST if split == "test" else VALIDATION),
        "Wrong P3 purpose or split",
    )
    allowed = batch.scope(split, [purpose], 0, matrix)["conditions"]
    requested = spec["conditions"]
    need(
        isinstance(requested, list)
        and requested
        and len(set(requested)) == len(requested)
        and set(requested) <= set(allowed),
        "Invalid P3 conditions",
    )
    if "draws" in spec:
        draws = spec["draws"]
        need(
            isinstance(draws, list)
            and draws
            and set(requested) != {"C0"}
            and all(type(d) is int and 1 <= d <= 3 for d in draws)
            and len(draws) == len(set(draws)),
            "Invalid P3 draws",
        )
    return pad_scope.selected(spec, versions([c for c in allowed if c in requested]))


def verify_weights(receipt, adapter):
    """复核 P0 独立登记的训练决策和权重身份，无须重读训练样本。"""
    if receipt["scope"] == "synthetic-Verify" or not b2.weighted(
        receipt["plan"]["conditions"]
    ):
        return
    compare("real B2", receipt["gates"]["real_b2"], "frozen")
    compare("real validation", receipt["gates"]["real_validation"], "checked")
    file, digest = b2_registration(adapter)
    lock = checked_json(file, digest)
    proof = receipt["b2"]
    compare("B2 registration", proof["registration"], digest)
    compare(
        "B2 receipt", proof["validation_receipt"], lock["validation_receipt_sha256"]
    )
    paired = next((x for x in receipt["upstream"] if x["stage"] == "paired"), None)
    need(paired, "Missing paired registration")
    ref = checked_json(Path(paired["receipt"]), paired["sha256"])
    vr, v = b2.registered(
        Path(ref["experiment"]["p0"]["validation_receipt"]),
        proof["validation_receipt"],
        "validation",
        "checked",
    )
    fr, f = b2.registered(
        Path(vr["experiment"]["p0"]["freeze_receipt"]),
        vr["dependencies"]["freeze_receipt"],
        "decision",
        "frozen",
    )
    compare("B2 validation digest", proof["validation"], vr["sha256"])
    compare("B2 freeze", proof["freeze"], fr["sha256"])
    compare("B2 frozen level", f["frozen"]["level"], "P99.9")
    compare("B2 frozen weights", proof["weights_id"], f["frozen"]["weights_id"])
    compare("B2 validated weights", proof["weights_id"], v["weights_id"])
    compare(
        "B2 batch",
        checked_json(Path(receipt["batch"]["path"]), receipt["batch"]["sha256"])["b2"],
        proof,
    )


def groups(rows, predictions, wanted, count):
    """固定一组的身份只依赖本组成员，单选、合跑和遍历顺序均不影响。"""
    picked = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        pair = row["condition"], row["draw"]
        if pair in wanted:
            picked[pair].append((row["video"], row["anchor"], pred))
    public, names = [], []
    for label, draw in wanted:
        clips = sorted(picked[label, draw], key=lambda x: x[:2])
        need(
            len(clips) == count == len({(v, a) for v, a, _ in clips}),
            f"Incomplete P3 group {label} {draw}",
        )
        members = [
            dict(position=i, token=p["token"], sha256=p["sha256"])
            for i, (_, _, p) in enumerate(clips)
        ]
        identity = fingerprint(members)
        public.append(dict(group=identity, expected=count, members=members))
        names.append(dict(group=identity, condition=label, draw=draw))
    public.sort(key=lambda g: g["group"])
    return public, names


def source(spec):
    """准备及复评分均从原登记重建次序，禁止沿用待验的组号与成员信息。"""
    run = Path(spec["pad_run"])
    need(
        run.is_absolute() and run.parent.name == "runs" and run.resolve() == run,
        "Invalid source PAD run",
    )
    base = run.parent.parent
    anchor = checked_ref(base / "seals" / (run.name + ".ref"))
    checked_ref(base / "baseline.ref")
    record = {}
    prepared, items, predictions = unseal(run, base / "private.json", record)
    cfg = prepared["config"]
    compare("P2 seal", record["seal_sha256"], anchor)
    compare("P2 input schema", cfg["schema"], pad_scope.BASELINE)
    compare("P2 detector", record["detector"], detector("B"))
    compare("P3 split", spec["split"], cfg["split"])
    compare("P3 scope", spec["scope"], cfg["scope"])
    compare("registered scope", prepared["scope"], cfg["scope"])
    receipt = checked_json(Path(cfg["batch_receipt"]), cfg["batch_sha256"])
    adapter = receipt["upstream"][0]["versions"]["reader"]["adapter"]
    matrix = batch.matrix_config(ROOT, audit_factory(adapter))
    wanted = selection(spec, matrix)
    with pad.accepted(cfg) as (root, rows, originals, ref):
        compare("P0 batch", prepared["batch"], ref)
        compare("P2 offsets", prepared["offsets"], pad_scope.offsets(rows))
        verify_weights(receipt, adapter)
        verify_inputs(run, prepared, items, predictions, root, rows, originals, record)
        public, names = groups(rows, predictions, wanted, len(originals))
    return public, dict(
        pad_seal=anchor,
        batch=ref,
        groups=names,
        matrix=matrix["sha256"],
        weights=receipt.get("b2"),
    )


def prepare(experiment):
    cfg = experiment.resolve()
    base = cfg.parent / "workdir/sor/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as receipt:
        raw = cfg.read_bytes()
        spec = yaml.safe_load(raw)
        need(isinstance(spec, dict), "Missing P3 configuration")
        receipt.update(
            schema=SCHEMA,
            config_sha256=sha256(raw).hexdigest(),
            implementation=sha(__file__),
        )
        if spec.get("schema") == PLAN:
            need(
                set(spec) == {"schema", "mode", "adapter"} and spec["mode"] == "Verify",
                "Invalid P3 plan",
            )
            dest = base / "plan.json"
            save(dest, dict(receipt, ok=True, config=spec, **plan(spec["adapter"])))
            return dest
        run = (cfg.parent / spec["pad_run"]).absolute()
        spec["pad_run"] = str(run)
        public, source_ref = source(spec)
        for group in public:
            for item in group["members"]:
                filename = item["token"] + ".npz"
                (folder / filename).write_bytes(
                    checked_bytes(run / filename, item["sha256"])
                )
        ticket = dict(schema=PUBLIC, mode="Verify", groups=public)
        name = fingerprint(ticket)
        dest = folder / (name + ".json")
        save(dest, ticket)
        save(
            base / "private.json",
            dict(receipt, ok=True, config=spec, source=source_ref, public=name),
        )
        registration = base / "prepared.json"
        save(
            registration,
            dict(
                public=name,
                private_sha256=sha(base / "private.json"),
                implementation=sha(__file__),
                detector=detector("B"),
            ),
        )
        (base / "prepared.ref").write_text(sha(registration) + "\n")
        return dest
