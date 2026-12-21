"""按表 21 核验训练人体分路，只给标定端提供原始可观测输入。"""

from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml
from atsr.observations import observed_coordinates
from utils.io import need, save, sha
from utils.readers import pad_training as profiles
from utils.readers.registry import (
    audit_factory,
    check_b2_inventory,
    partition_validator,
    training_validator,
)
from ..pad_contract import arrays_id, attempt, checked_json, checked_bytes
from . import research, training
from .acceptance import compare
from .build import fingerprint

SCHEMA = "atsr.pad.calibration.v1"
TRAIN = "atsr.pad.train.public.v1"


def sources(spec, directory):
    need(
        isinstance(spec, dict)
        and set(spec)
        == {
            "schema",
            "mode",
            "scope",
            "purpose",
            "split",
            "table21_receipt",
            "table21_sha256",
        }
        and spec["schema"] == SCHEMA
        and spec["mode"] == "Verify"
        and spec["split"] == "train"
        and spec["purpose"] == "calibration",
        "Expected Verify training calibration",
    )
    ref = (directory / spec["table21_receipt"]).resolve()
    receipt = checked_json(ref, spec["table21_sha256"])
    compare("table 21 receipt", ref.stem, fingerprint(receipt))
    exp = receipt["experiment"]
    opts = exp["p0"]
    need(
        opts["splits"] == ["train"]
        and opts["mode"] == "Verify"
        and not set(opts) - {"splits", "mode", "artifacts", "fixture"},
        "Only training table 21 accepted",
    )
    synthetic = "fixture" in opts
    compare(
        "scope", spec["scope"], "synthetic-Verify" if synthetic else "registered-Verify"
    )
    cfg = receipt["dataset"]
    adapter = cfg["adapter"]
    profile = profiles.calibration_profile(adapter)
    if not synthetic:
        compare(
            "registered training receipt",
            spec["table21_sha256"],
            profile["table21_sha256"],
        )
    dataset = Path(receipt["dataset_path"])
    compare("dataset", cfg, yaml.safe_load(dataset.read_bytes()))
    factory = audit_factory(adapter)
    factory.validate_config(cfg)
    origin = ref.parents[3]
    source = factory(cfg, (origin / exp["project_root"]).resolve(), origin, opts)
    compare("synthetic", source.synthetic, synthetic)
    inv = check_b2_inventory(adapter, source, "train")
    archive = Path(receipt["artifact"])
    body = checked_json(archive, receipt["sha256"])
    compare("artifact", archive.stem, fingerprint(body))
    context = research.code_context(source, cfg, dataset)
    # 历史表 21 的外层调度器可不同，实算代码和人体分路由 human_records 逐项核对。
    if not synthetic:
        context.pop("implementation")
    for field, value in context.items():
        compare(field, body[field], value)
    root, rows, _ = training.human_records(source, ref, dataset, "train")
    compare("training roster", len(rows), len(body["records"]))
    names = profile["joints"]
    videos = sorted({row["video"] for row in rows})
    partition_validator(adapter)(source, "train", videos, rows, names)
    need(
        sha(ref) == spec["table21_sha256"] and sha(archive) == receipt["sha256"],
        "Training source changed",
    )
    evidence = dict(
        artifact=receipt["sha256"],
        inventory=inv,
        source=body["source_sha256"],
        reader=body["reader"],
        dataset=body["dataset_sha256"],
        table21_version=body["implementation"],
        videos=videos,
    )
    return source, root, rows, cfg, profile, evidence


def prepare(config):
    cfg = config.resolve()
    base = cfg.parent / "workdir/calibration/Verify" / uuid4().hex
    folder = base / "public"
    folder.mkdir(parents=True)
    with attempt(base, "atsr-inputs") as record:
        raw = cfg.read_bytes()
        record.update(
            schema=SCHEMA,
            config_sha256=sha256(raw).hexdigest(),
            implementation=sha(__file__),
        )
        spec = yaml.safe_load(raw)
        source, root, rows, dataset, profile, evidence = sources(spec, cfg.parent)
        record.update(config=spec, origin=evidence, expected=len(rows))
        validate = training_validator(dataset["adapter"])
        inputs = []
        members = []
        for row in rows:
            record["current"] = row["sample"]
            validate(row)
            src = row["sources"]["human"]
            need(
                (source.root / src["path"]).resolve().is_relative_to(source.root)
                and source.registry["hashes"].get(src["path"]) == src["sha256"],
                "Unregistered training source",
            )
            video, xy, valid, names = source.human_record(row)
            compare("source video", video, row["video"])
            compare("joints", list(names), profile["joints"])
            pop = row["population"]
            detail = root / pop["detail"]
            need(
                detail.is_relative_to(root) and detail.stem == pop["sha256"],
                "Invalid population reference",
            )
            checked_bytes(detail, pop["sha256"])
            identity = dict(
                sample=row["sample"],
                split="train",
                condition="C0",
                draw=None,
                seed=None,
                video=video,
                frames=row["frames"],
                persons=dataset["person_ids"],
                source_sha256=src["sha256"],
                detail=pop["sha256"],
            )
            values = dict(
                xy=observed_coordinates(xy, valid),
                observed=valid,
                occupied=valid.any(axis=(0, 2)),
                frames=np.asarray(row["frames"]),
                persons=np.asarray(dataset["person_ids"]),
                anchor=np.asarray(row["frames"][-dataset["frame_offsets"][0]]),
            )
            member = dict(identity, restricted_id=arrays_id(values))
            token = fingerprint(member)
            target = folder / (token + ".npz")
            np.savez_compressed(target, **values)
            inputs.append(dict(token=token, sha256=sha(target)))
            members.append(dict(member, token=token))
        record.pop("current")
        ticket = dict(
            schema=TRAIN,
            mode="Verify",
            scope=spec["scope"],
            adapter=profile["adapter"],
            profile=profile["sha256"],
            implementation=sha(__file__),
            inputs=inputs,
        )
        path = folder / (fingerprint(ticket) + ".json")
        save(
            base / "private.json",
            dict(
                record, ok=True, members=members, actual=len(inputs), public=path.name
            ),
        )
        save(path, ticket)
        save(
            base / "prepared.json",
            dict(public=sha(path), private=sha(base / "private.json")),
        )
        # 只交给标定端不可逆的登记摘要，不传评分侧名册或路径。
        save(
            base / "training.ref",
            dict(public=sha(path), preparation=sha(base / "prepared.json")),
        )
        (base / "training.sha256").write_text(sha(base / "training.ref") + "\n")
        return path
