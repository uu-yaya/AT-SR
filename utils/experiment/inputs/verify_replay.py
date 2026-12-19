"""Verify 入口按原回执核对全部成员。独立重建不打开原有可观测或评价缓存。"""

from pathlib import Path
from time import time_ns
import numpy as np
import yaml

from utils.io import read, save, sha
from utils.readers.observations import RegisteredObservations
from utils.readers.registry import audit_factory
from . import acceptance
from .acceptance import compare
from .build import fingerprint
from .reconstruction import rebuild_batch, check_cache, verify_arrays
from .research import code_context, prepare_research


def load_reference(config, ref):
    receipt = read(ref)
    compare("receipt", fingerprint(receipt), ref.stem)
    if not receipt["ok"] or "acceptance" not in receipt:
        raise ValueError("Generation has no trusted acceptance record")
    spec = yaml.safe_load(config.read_bytes())
    opts = spec["p0"]
    if opts["mode"] != "Verify" or not ("fixture" in opts or "observations" in opts):
        raise ValueError("Expected a synthetic Verify source")
    directory = config.parent
    root = (directory / spec["project_root"]).resolve()
    artifacts = (root / opts.get("artifacts", "artifacts")).resolve()
    dataset = directory / spec["dataset"]
    cfg = yaml.safe_load(dataset.read_bytes())
    source_type = audit_factory(cfg["adapter"])
    source_type.validate_config(cfg)
    src = (
        RegisteredObservations(directory, opts, cfg)
        if "observations" in opts
        else source_type(cfg, root, directory, opts)
    )
    if not src.synthetic:
        raise ValueError("Expected synthetic data")
    link = receipt["acceptance"]
    baseline = acceptance.read_seal(link)
    compare(
        "acceptance binding",
        read(artifacts / "Verify/accepted" / (link["binding"] + ".ref")),
        link,
    )
    compare(
        "acceptance implementation",
        acceptance.verifier_version(),
        baseline["implementation"],
    )
    for k, v in receipt["dependencies"].items():
        compare(k, sha(directory / opts[k]), v)
    compare("experiment", spec, receipt["experiment"])
    compare("dataset", cfg, receipt["dataset"])
    compare("classes", cfg["classes"], baseline["classes"])
    expected = baseline["versions"]
    for k, v in code_context(src, cfg, dataset).items():
        if k != "formal":
            compare(k, v, expected[k])
    from utils.readers import anatomy

    for group in ("generator", "direction_generator"):
        for name, digest in expected.get(group, {}).items():
            file = (
                Path(anatomy.__file__)
                if name == "anatomy.py"
                else Path(__file__).with_name(name)
            )
            compare(name, sha(file), digest)
    if "feature_dependencies" in expected:
        compare(
            "feature_dependencies",
            source_type.feature_versions(),
            expected["feature_dependencies"],
        )
    for s in baseline["sparse"]["off_id"].values():
        if s["group"] == "weighted":
            compare(
                "weights", sha(directory / opts["fixture_weights"]), s["weight_sha256"]
            )
    body = read(receipt["artifact"])
    compare("versions", acceptance.versions(body), expected)
    compare("inputs", acceptance.by_identity(body["inputs"]), baseline["inputs"])
    baseline = dict(baseline, inputs=body["inputs"])
    for field, kind in (
        ("directions", "direction_id"),
        ("selections", "off_id"),
        ("manifests", "miss_id"),
    ):
        for doc in body.get(field, []):
            if field != "manifests" or "added" in doc:
                compare(field, doc, baseline["sparse"][kind][doc[kind]])
    compare("generation", sha(receipt["artifact"]), receipt["sha256"])
    compare(
        "independent checks",
        sum("observable_id" in i for i in body["inputs"]),
        receipt["independent_checks"],
    )
    return src, cfg, artifacts, baseline, link


def export(root, row, sample, obs, truth):
    identity = acceptance.handoff_identity(row, sample)
    token = fingerprint(identity)
    public = root / "public" / (token + ".npz")
    private = root / "evaluation_only" / (token + ".npz")
    np.savez_compressed(public, **obs)
    np.savez_compressed(private, **truth)
    visible = sha(public)
    secret = sha(private)
    verify_arrays(public, obs, visible)
    verify_arrays(private, truth, secret)
    return dict(
        identity=identity,
        token=token,
        observable=str(public),
        evaluation_only=str(private),
        observable_sha256=visible,
        truth_sha256=secret,
    )


def replay(source, cfg, artifacts, baseline, folder, op):
    (folder / "public").mkdir(parents=True)
    (folder / "evaluation_only").mkdir()
    rows = []
    for row, clip, obs, truth in rebuild_batch(
        source, cfg, artifacts, baseline, mode="Verify"
    ):
        if op == "reuse":
            check_cache(artifacts, row, obs, truth)
        rows.append(export(folder, row, clip.name, obs, truth))
    return rows


def execute(config, ref, op):
    config = config.resolve()
    folder = config.parent / "workdir" / "inputs" / op / str(time_ns())
    folder.mkdir(parents=True)
    try:
        return run(config, ref, op, folder)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        save(
            folder / "failure.json",
            dict(ok=False, source_receipt=str(ref), operation=op, difference=str(exc)),
        )
        raise


def run(config, ref, op, folder):
    src, cfg, artifacts, baseline, link = load_reference(config, ref)
    if op == "regenerate":
        return prepare_research(config, baseline["stage"], previous=link)
    rows = replay(src, cfg, artifacts, baseline, folder, op)
    public = dict(
        schema="atsr.verify.public.v1",
        inputs=[dict(token=r["token"], sha256=r["observable_sha256"]) for r in rows],
    )
    path = folder / "public" / (fingerprint(public) + ".json")
    save(path, public)
    pending = [r for r in baseline["inputs"] if r["state"] == "awaiting_offset"]
    result = dict(
        operation=op,
        pending=pending,
        scope=baseline["scope"],
        acceptance=link,
        source_receipt=ref.stem,
        inputs=rows,
        classes=cfg["classes"],
        public=str(path),
        public_sha256=sha(path),
        ok=True,
    )
    report = folder / (fingerprint(result) + ".json")
    save(report, result)
    print(report)
