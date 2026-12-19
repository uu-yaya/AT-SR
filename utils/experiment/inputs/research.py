"""输入准备中的独立核验。共享产物按内容寻址，每次调用另存实验回执。"""

from pathlib import Path
import sys
import inspect
from uuid import uuid4

import numpy as np
import yaml

from utils.io import now, read, save, sha
from utils.readers.registry import reader_type, reader_identity, audit_factory
from .build import fingerprint


def verify_guard(config, stage):
    """Verify 准备、回放及恢复使用同一目录锁，覆盖末次核验与失败回滚。"""
    from contextlib import nullcontext
    from filelock import FileLock

    if stage not in (None, "paired", "offsets", "missing", "c14"):
        return nullcontext()
    spec = yaml.safe_load(config.read_bytes())
    opts = spec["p0"]
    if opts.get("mode") != "Verify":
        return nullcontext()
    root = (
        config.resolve().parent
        / spec["project_root"]
        / opts.get("artifacts", "artifacts")
    )
    return FileLock(str(root.resolve() / "Verify" / "recovery.lock"))


def code_context(source, cfg, dataset):
    return dict(
        implementation=sha(Path(__file__)),
        formal=False,
        reader=reader_identity(cfg["adapter"], reader_type(cfg["adapter"])),
        source_reader_sha256=sha(Path(inspect.getfile(type(source)))),
        dataset_sha256=sha(dataset),
        numpy=np.__version__,
    )


def independent(conditions, options):
    """登记原包不得以夹具代替 B2。独立条件无须读取任何冻结材料。"""
    from .b2 import weighted

    if {"fixture_weights", "selection_probe"}.intersection(options):
        raise ValueError("B2: fixture settings are forbidden on registered data")
    if weighted(conditions) and (
        options.get("mode") != "Verify" or not options.get("validation_receipt")
    ):
        raise ValueError("Real weighted inputs require B2 validation in Verify")


def prepare_research(config: Path, stage: str, *, previous=None, upgrade=None):
    config = config.resolve()
    directory = config.parent
    spec = yaml.safe_load(config.read_bytes())
    options = spec["p0"].copy()
    if previous is not None:
        options["operation"] = "regenerate"
    if upgrade is not None:
        options["operation"]="resume"
    allowed = {"mode", "splits", "artifacts", "fixture"}
    if stage in ("missing", "c14", "offsets", "paired"):
        allowed.update({"observations", "protocol", "conditions", "operation"})
    if stage in ("offsets", "paired"):
        allowed.add("validation_receipt")
    if stage == "offsets":
        allowed.update({"fixture_weights","selection_probe"})
    if stage == "paired":
        allowed.add("fixture_weights")
        if options["mode"] != "Verify":
            raise ValueError("Paired offsets require Verify")
    if stage in ("decision","validation"):
        allowed.update({"weight_receipt","table21_receipt","decision" if stage == "decision" else "freeze_receipt"})
        if options["mode"]!="Verify" or options["splits"] != (["train"] if stage=="decision" else ["validation"]):
            raise ValueError("Expected a single appropriate split in Verify")
    if stage == "weights":
        allowed.add("table21_receipt")
        if options["splits"] != ["train"] or options["mode"] != "Verify":
            raise ValueError("Weight evidence requires only the training split in Verify")
    unknown = (set(options) - allowed) | (set(spec) - {"schema", "project_root", "dataset", "p0", "name"})
    if unknown:
        raise ValueError(f"Unsupported {stage} overrides: {sorted(unknown)}")
    mode = options["mode"]
    if spec["schema"] != "atsr.experiment.v2" or mode not in ("Debug", "Verify"):
        raise ValueError("P0 checks require Debug or Verify, never Formal")
    if stage in ("paired","missing","offsets","c14") and not {"observations","fixture"}.intersection(options):
        independent(options.get("conditions",["C14"]),options)
    root = (directory / spec["project_root"]).resolve()
    dataset = directory / spec["dataset"]
    cfg = yaml.safe_load(dataset.read_bytes())
    factory = audit_factory(cfg["adapter"])
    factory.validate_config(cfg)
    artifacts = (root / options.get("artifacts", "artifacts")).resolve()
    shared = artifacts / mode / stage
    generation: dict = {}
    if stage in ("missing", "c14", "offsets", "paired"):
        from .manifests import prepare_missing
        from utils.readers.observations import RegisteredObservations

        if "observations" in options and "fixture" in options:
            raise ValueError("Select one source of observations")
        source = (
            RegisteredObservations(directory, options, cfg)
            if "observations" in options
            else factory(cfg, root, directory, options)
        )
        if stage in ("offsets", "paired"):
            from .selection import prepare_selections
            from utils.readers.anatomy import joint_names

            from . import b2

            binding = None
            if source.synthetic and "validation_receipt" in options:
                raise ValueError("Synthetic sources cannot consume B2 receipts")
            if not source.synthetic and b2.weighted(options["conditions"]):
                binding, proof, _ = b2.verified(source, dataset, directory / options["validation_receipt"])
                if upgrade is not None:
                    raise ValueError("B2 changes require independent registration")
            result, generation = prepare_selections(source, options, directory, artifacts, joint_names(cfg), binding=binding)
            if binding is not None:
                result["b2"] = proof
            if stage == "paired":
                from .offset_inputs import prepare_pairs

                existing=None
                if upgrade is not None:
                    existing=upgrade["uniform"]
                    for item in result["selections"]:
                        if item["group"]=="weighted" and item["weight_sha256"]!=upgrade["approved"]:
                            raise ValueError("Weights changed after approval")
                prepare_pairs(source, options, artifacts, joint_names(cfg), result, generation,uniform=existing)
        elif stage == "c14" or options.get("conditions") == ["C14"]:
            from .whole_window import prepare_c14

            check = factory.check_window if stage == "c14" else None
            result, generation = prepare_c14(source, options, directory, artifacts, check)
            if check is not None:
                result["feature_dependencies"] = factory.feature_versions()
        else:
            result, generation = prepare_missing(source, options, directory, artifacts)
    else:
        source = factory(cfg, root, directory, options)
        if stage in ("decision","validation"):
            from .weight_review import review
            result = review(source,options,directory,dataset,artifacts,stage)
        elif stage == "weights":
            from .training import prepare_evidence

            result = prepare_evidence(source, directory / options["table21_receipt"], dataset, shared, artifacts)
        else:
            result = source.scan()
        if stage == "table21":
            from .table21 import summarize

            summarize(source, result, shared, artifacts)
    result.update(mode=mode, **code_context(source,cfg,dataset))
    shared.mkdir(parents=True, exist_ok=True)
    path = shared / (fingerprint(result) + ".json")
    if path.exists():
        if fingerprint(read(path)) != path.stem:
            raise ValueError(f"Damaged audit reference: {path}")
    else:
        save(path, result)
    work = directory / "workdir" / "inputs" / stage
    work.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        run_id=uuid4().hex,
        artifact=str(path),
        sha256=sha(path),
        experiment=spec,
        generation=generation,
        dataset=cfg,
        config_sha256=sha(config),
        dependencies={
            k: sha(directory / options[k]) for k in ("observations", "protocol", "fixture", "table21_receipt", "weight_receipt", "freeze_receipt") if k in options
        },
        dataset_path=str(dataset.resolve()),
        time=now(),
        command=sys.argv,
        source=str(source.root),
        ok=result["ok"],
    )
    if "b2" in result:
        receipt["dependencies"]["validation_receipt"] = result["b2"]["validation_receipt"]
    if upgrade is not None:
        receipt["upgrade"] = dict(approved=upgrade["approved"], prior=upgrade["prior"])
    if "decision" in options:
        receipt["dependencies"]["decision"] = result["decision_sha256"]
    if (
        stage in ("missing", "paired", "c14")
        and mode == "Verify"
        and result["ok"]
        and any("observable_id" in i for i in result["inputs"])
    ):
        from .acceptance import register

        try:
            receipt["acceptance"], pairs = register(
                artifacts, stage, source, cfg, result, previous, upgrade=upgrade
            )
            if upgrade is not None:
                receipt["upgrade"]["pairs"] = pairs
            receipt["independent_checks"] = sum(
                "observable_id" in i for i in result["inputs"]
            )
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            receipt.update(ok=False, difference=str(exc))
            save(work / (fingerprint(receipt) + ".json"), receipt)
            raise
    ref = work / (fingerprint(receipt) + ".json")
    if "acceptance" in receipt:
        # 配置、命令、来源摘要和此次运行身份在首次独立核验后共同封存。
        folder = artifacts / "Verify" / "generations"
        folder.mkdir(parents=True, exist_ok=True)
        proof = folder / (receipt["run_id"] + ".json")
        if proof.exists() or proof.resolve() != proof:
            raise ValueError(f"Invalid generation registration {proof}")
        save(proof, dict(receipt=ref.stem, binding=receipt["acceptance"]["binding"]))
    save(ref, receipt)
    if upgrade is not None:
        if not result["ok"]:
            raise ValueError(f"New weighted batch incomplete: {ref}")
        return ref
    print(ref)
    if not result["ok"]:
        raise SystemExit(2)
