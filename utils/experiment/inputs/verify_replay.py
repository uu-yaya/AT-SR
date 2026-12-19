"""Verify 入口按原回执核对全部成员。独立重建不打开原有可观测或评价缓存。"""

from pathlib import Path
from time import time_ns
import numpy as np
import yaml

from utils.io import read, save, sha
from utils.readers.observations import RegisteredObservations
from utils.readers.registry import audit_factory
from . import acceptance, b2
from .acceptance import compare
from .build import fingerprint
from .reconstruction import rebuild_batch, check_cache, verify_arrays
from .research import code_context, prepare_research


def request(spec):
    # 输出根目录和文件位置可迁移。依赖文件按内容另行核对。
    opts = spec["p0"]
    paths = {
        "artifacts",
        "observations",
        "fixture",
        "protocol",
        "fixture_weights",
        "validation_receipt",
        "operation",
    }
    return dict(
        schema=spec["schema"],
        source=next(
            (k for k in ("observations", "fixture") if k in opts), "registered"
        ),
        options={k: v for k, v in opts.items() if k not in paths},
    )


def load_reference(
    config,
    ref,
    *,
    related=False,
    defer_weights=False,
    batch_conditions=None,
    snapshot=None,
    own_protocol=False,
):
    receipt = snapshot if snapshot is not None else read(ref)
    compare("receipt", fingerprint(receipt), ref.stem)
    if not receipt["ok"] or "acceptance" not in receipt:
        raise ValueError("Generation has no trusted acceptance record")
    spec = yaml.safe_load(config.read_bytes())
    if batch_conditions is not None:
        compare(
            "observation type",
            request(spec)["source"],
            request(receipt["experiment"])["source"],
        )
    if related:
        common = spec["p0"]
        opts = dict(receipt["experiment"]["p0"])
        for key in (
            "observations",
            "fixture",
            "protocol",
            "artifacts",
            "fixture_weights",
            "validation_receipt",
        ):
            if key == "protocol" and own_protocol:
                continue
            if key in common and key in opts:
                opts[key] = common[key]
        spec = dict(spec, p0=opts)
    opts = spec["p0"]
    if len({"fixture", "observations"}.intersection(opts)) > 1:
        raise ValueError("Select one source of observations")
    original_request = request(receipt["experiment"])
    project_uniform = (
        opts.get("conditions") == ["C13"]
        and "C13" in original_request["options"]["conditions"]
        and len(original_request["options"]["conditions"]) > 1
    )
    if project_uniform:
        original_request["options"]["conditions"] = ["C13"]
    compare("experiment", request(spec), original_request)
    if opts["mode"] != "Verify":
        raise ValueError("Expected Verify mode")
    if original_request["source"] == "registered":
        from .research import independent

        independent(batch_conditions or opts.get("conditions", ["C14"]), opts)
        if defer_weights:
            raise ValueError("Recovery is restricted to synthetic Verify")
    elif "validation_receipt" in opts:
        raise ValueError("Synthetic sources cannot consume B2 receipts")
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
    domain = "synthetic-Verify" if src.synthetic else "registered-Verify"
    compare("source domain", src.synthetic, original_request["source"] != "registered")
    original = receipt["acceptance"]
    folder = artifacts / "Verify/accepted"
    link = acceptance.local_reference(folder, original)
    # 独立回放、复用、恢复与批次都只认首次核验后的原始生成登记。
    from uuid import UUID

    run_id = UUID(hex=receipt["run_id"]).hex
    proof = artifacts / "Verify" / "generations" / (run_id + ".json")
    compare("generation path", proof.resolve() == proof, True)
    compare(
        "registered generation",
        read(proof),
        dict(receipt=ref.stem, binding=link["binding"]),
    )
    baseline = acceptance.read_seal(link, scope=domain)
    declared = receipt["experiment"]["p0"].get("conditions", ["C14"])
    compare(
        "sealed conditions",
        sorted({row["condition"] for row in baseline["inputs"]}),
        sorted(declared),
    )
    compare(
        "consumers",
        acceptance.consumers(folder).get(link["binding"]),
        acceptance.usage(link, baseline["inputs"]),
    )
    compare(
        "acceptance binding",
        acceptance.local_reference(folder, read(folder / (link["binding"] + ".ref"))),
        link,
    )
    compare(
        "acceptance implementation",
        acceptance.verifier_version(),
        baseline["implementation"],
    )
    from .dependencies import check_protocol

    check_protocol(
        artifacts,
        baseline,
        batch_conditions or {r["condition"] for r in baseline["inputs"]},
    )
    if batch_conditions is not None:
        from .dependencies import digest, reassemble

        # 先按独立封存的生成顺序还原汇总，防止修改计数或配对后重签回执。
        if baseline["stage"] == "paired" and batch_conditions == {"C13"}:
            project_uniform = True
        expected_body = reassemble(baseline)
        compare(
            "summary identity",
            Path(receipt["artifact"]).stem,
            fingerprint(expected_body),
        )
        compare("summary checksum", receipt["sha256"], digest(expected_body))
        compare(
            "dependency keys",
            sorted(receipt["dependencies"]),
            sorted(
                ["protocol"]
                + ([original_request["source"]] if src.synthetic else [])
                + (
                    ["validation_receipt"]
                    if not src.synthetic
                    and baseline["stage"] == "paired"
                    and b2.weighted(original_request["options"]["conditions"])
                    else []
                )
            ),
        )
    for k, v in receipt["dependencies"].items():
        if k == "validation_receipt" and project_uniform:
            continue
        if k == "protocol" and batch_conditions == {"C0"}:
            # C0 只绑定协议版本，允许独立配置省去轮次和种子。
            compare(
                "clean version",
                read(directory / opts[k])["version"],
                baseline["versions"]["protocol"]["version"],
            )
        elif k == "fixture":
            compare("fixture", src.registration, baseline["registration"])
        elif k == "observations":
            src.check_registration(baseline["registration"], diagnose=defer_weights)
        else:
            compare(k, sha(directory / opts[k]), v)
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
    real = None
    if (
        not src.synthetic
        and baseline["stage"] == "paired"
        and not project_uniform
        and b2.weighted(opts["conditions"])
    ):
        real, proof, _ = b2.verified(
            src, dataset, directory / opts["validation_receipt"]
        )
        compare(
            "B2 registration",
            receipt["dependencies"]["validation_receipt"],
            proof["validation_receipt"],
        )
    for s in baseline["sparse"]["off_id"].values():
        if not project_uniform and not defer_weights and s["group"] == "weighted":
            if real is not None:
                compare("B2 selection", {k: s[k] for k in real}, real)
            else:
                compare(
                    "weights",
                    sha(directory / opts["fixture_weights"]),
                    s["weight_sha256"],
                )
    artifact = artifacts / "Verify" / baseline["stage"] / Path(receipt["artifact"]).name
    if defer_weights and not project_uniform:
        from .dependencies import digest, reassemble

        body = reassemble(baseline)
        compare("derived generation", digest(body), receipt["sha256"])
        compare("derived identity", fingerprint(body), artifact.stem)
        baseline["summary"] = (
            str(artifact.relative_to(artifacts)),
            body,
            receipt["sha256"],
        )
    else:
        body = read(artifact)
    compare(
        "approval",
        bool(body["ok"])
        and body["synthetic"] is src.synthetic
        and not body["formal"]
        and body["mode"] == "Verify",
        True,
    )
    if real is not None:
        compare("B2 provenance", body["b2"], proof)
        baseline["b2"] = proof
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
    if "summary" not in baseline:
        compare("generation", sha(artifact), receipt["sha256"])
    compare(
        "independent checks",
        sum("observable_id" in i for i in body["inputs"]),
        receipt["independent_checks"],
    )
    if project_uniform:
        from .dependencies import subset

        baseline = subset(
            baseline, [row for row in baseline["inputs"] if row["condition"] == "C13"]
        )
        baseline["uniform_only"] = True
    if "fixture_weights" in opts and not project_uniform:
        baseline["weight_path"] = directory / opts["fixture_weights"]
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
    if op == "reuse":
        from .dependencies import confirm

        confirm(artifacts, baseline)
    if op == "regenerate" and not src.synthetic:
        raise ValueError("Only read-only replay and reuse on registered Verify")
    if op == "regenerate":
        if baseline.get("uniform_only"):
            raise ValueError(
                "Cannot regenerate a projection. Request all original conditions"
            )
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
        uniform_only=baseline.get("uniform_only", False),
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
