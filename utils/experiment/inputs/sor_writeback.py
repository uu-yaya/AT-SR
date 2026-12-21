"""2.3 B。合并同一 P0 登记上的 P2 完整 PAD 和 P3 补充 C7。"""

from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from utils.io import need, save, sha
from ..pad_contract import checked_json, checked_bytes, checked_ref, detector, attempt
from ..predict.sor_extra import PUBLIC
from ..scoring.pad import verify_inputs
from . import sor, sor_stage, sor_extra, sor_joint, sor_sweep
from .acceptance import compare
from .build import fingerprint

PURPOSE = "2.3B"


def source(cfg):
    spec = dict(cfg)
    supplement = spec.pop("c7_run")
    need(
        spec["purpose"] == PURPOSE
        and spec["scope"] == "synthetic-Verify"
        and spec["split"] == "test",
        "Expected synthetic 2.3B Verify",
    )
    rest = [c for c in spec["conditions"] if c != "C7"]
    need(
        "C7" in spec["conditions"] and bool(rest) == ("pad_run" in spec),
        "Invalid C7 request",
    )
    run = Path(supplement)
    digest, prepared, items, preds, record = sor_joint.sealed(run)
    with sor_extra.accepted(prepared["config"]) as (
        root,
        rows,
        orig,
        ref,
        matrix,
        weights,
    ):
        compare("C7 batch", ref, prepared["batch"])
        wanted = sor.selection(dict(spec, pad_run=spec.get("pad_run")), matrix)
        verify_inputs(run, prepared, items, preds, root, rows, orig, record)
        groups, names = sor.groups(
            rows, preds, [x for x in wanted if x[0] == "C7"], len(orig)
        )
    info = dict(c7_seal=digest, batch=ref, matrix=matrix["sha256"], weights=weights)
    if rest:
        # 整体轮次已经过 selection 核验。拆出单独 C0 时不向它传递 C7 的轮次。
        subset = dict(spec, conditions=rest)
        if rest == ["C0"]:
            subset.pop("draws", None)
        extra, other = sor.source(subset)
        for k in ("batch", "matrix", "weights"):
            compare("paired " + k, info[k], other[k])
        info["pad_seal"] = other["pad_seal"]
        groups.extend(extra)
        names.extend(other["groups"])
    names.sort(key=lambda g: wanted.index((g["condition"], g["draw"])))
    compare("requested groups", [(g["condition"], g["draw"]) for g in names], wanted)
    return sorted(groups, key=lambda g: g["group"]), dict(info, groups=names)


def prepare(experiment):
    cfg = experiment.resolve()
    raw = cfg.read_bytes()
    try:
        spec = yaml.safe_load(raw)
    except yaml.YAMLError:
        spec = None
    if not isinstance(spec, dict) or spec.get("purpose") != PURPOSE:
        return sor_sweep.prepare(experiment)
    if "c7_run" not in spec:
        # 保留只用 P2 来源的原公开票据和普通报警索引入口。
        ticket = sor_sweep.prepare(experiment)
        base = ticket.parents[1]
        digest = checked_ref(base / "prepared.ref")
        reg = checked_json(base / "prepared.json", digest)
        prepared = checked_json(base / "private.json", reg["private_sha256"])
        with attempt(base, "atsr-inputs") as rec:
            rec.update(stage="writeback", config=prepared["config"])
            compare("purpose", prepared["config"]["purpose"], PURPOSE)
            sor_stage.check_source(prepared["source"])
            grant(base, digest)
        return ticket
    base = cfg.parent / "workdir/sor/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as rec:
        for k in ("pad_run", "c7_run"):
            if k in spec:
                spec[k] = str((cfg.parent / spec[k]).absolute())
        # 保留公共组加载器的版本契约，本用途的实现独立绑定到私有登记和预测版本。
        rec.update(
            schema=sor.SCHEMA,
            config=spec,
            config_sha256=sha256(raw).hexdigest(),
            implementation=sor_extra.implementation(True),
            writeback_sha256=sha(__file__),
        )
        groups, ref = source(spec)
        sor_stage.check_source(ref)
        rec["source"] = ref
        paths = {
            g["group"]: Path(spec["c7_run" if g["condition"] == "C7" else "pad_run"])
            for g in ref["groups"]
        }
        for g in groups:
            for m in g["members"]:
                file = m["token"] + ".npz"
                with (folder / file).open("xb") as f:
                    f.write(checked_bytes(paths[g["group"]] / file, m["sha256"]))
        ticket = dict(schema=PUBLIC, mode="Verify", groups=groups)
        name = fingerprint(ticket)
        path = folder / (name + ".json")
        save(path, ticket)
        save(base / "private.json", dict(rec, ok=True, public=name))
        reg = base / "prepared.json"
        save(
            reg,
            dict(
                public=name,
                private_sha256=sha(base / "private.json"),
                implementation=rec["implementation"],
                detector=detector(),
                schema=PUBLIC,
            ),
        )
        digest = sha(reg)
        (base / "prepared.ref").write_text(digest + "\n")
        grant(base, digest)
        return path


def grant(base, digest):
    for name, parts in (
        ("stage", ["writeback", digest]),
        ("writeback", [digest, sha(__file__)]),
    ):
        with (base / (name + ".ref")).open("x") as f:
            f.write(fingerprint(parts) + "\n")


def bind(private, groups, reg, *, producer_sha256=None):
    p = checked_json(private, reg["private_sha256"])
    need(
        p["entry"] == "atsr-inputs"
        and p["mode"] == "Verify"
        and p["ok"] is True
        and p["schema"] == sor.SCHEMA,
        "Wrong writeback preparation",
    )
    # 只读复评使用已经匹配过封存和权限的生产版本，再以原始参数重建每个组。
    compare(
        "writeback version", p["writeback_sha256"], producer_sha256 or sha(__file__)
    )
    for k in ("implementation", "public"):
        compare(k, p[k], reg[k])
    expected, ref = source(p["config"])
    compare("registered source", p["source"], ref)
    compare("ordered members", groups, expected)
    return p
