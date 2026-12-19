"""只消费独立验收过的输入。按请求展开表 29，Verify 登记不授予正式运行资格。"""

from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import BadZipFile
import zlib
import platform
import numpy as np
from time import time_ns

import yaml

from utils.io import need, read, save, sha, now
from .batch_evidence import catalog, gates, record_checks, check_coverage
from utils.readers.observations import RegisteredObservations
from utils.readers.registry import audit_factory
from .build import fingerprint
from .manifests import protocol
from .batch_records import versions


# 先取各实验的条件并集，再展开轮次。C0 没有轮次和种子。
def matrix_config(root, adapter):
    from . import directions, whole_window, selection

    file, expected = adapter.batch_config
    data = (root / file).read_bytes()
    digest = sha256(data).hexdigest()
    need(
        digest == expected,
        f"Changed experiment matrix {file}: expected {expected}, got {digest}",
    )
    matrix = yaml.safe_load(data)
    limits = dict(
        whole_window=whole_window.LIMIT,
        selection=selection.LIMIT,
        direction=directions.LIMIT,
    )
    need(matrix["max_attempts"] == limits, f"Generator limits differ from {file}")
    return dict(matrix, sha256=digest, max_attempts=limits)


def scope(split, requested, count, matrix_config):
    target = matrix_config["target"]
    test = matrix_config["test"]
    validation = matrix_config["validation"]
    subsets = matrix_config["subsets"]
    need(
        split in target and isinstance(requested, list) and requested,
        "Expected experiments and a research split",
    )
    matrix = {**test, **subsets} if split == "test" else validation
    direct = range(16) if split == "test" else (0, 3, 4, 5)
    matrix = {**matrix, **{f"C{i}": (i,) for i in direct}}
    names = {}
    for name in requested:
        for key in test if name == "local" and split == "test" else (name,):
            need(key in matrix, f"Unexpected {split} experiment {key}")
            names[key] = matrix[key]
    used: set[str] = set()
    experiments = []
    for key, conditions in names.items():
        labels = [f"C{i}" for i in conditions]
        size = len(versions(labels))
        experiments.append(
            dict(
                experiment=key,
                conditions=labels,
                versions=size,
                shared_versions=len(versions(used.intersection(labels))),
                expected_records=count * size,
            )
        )
        used.update(labels)
    labels = sorted(used, key=lambda c: int(c[1:]))
    total = len(versions(labels))
    return dict(
        split=split,
        matrix_version=matrix_config["version"],
        matrix_sha256=matrix_config["sha256"],
        max_attempts=matrix_config["max_attempts"],
        experiments=experiments,
        conditions=labels,
        clips=count,
        versions=total,
        expected_records=total * count,
        protocol_clips=target[split],
        protocol_records=total * target[split],
        recognition_runs=None,
    )


def configuration(config, spec, request, report):
    opts = spec["p0"]
    need(
        spec["schema"] == "atsr.experiment.v2" and opts["mode"] == "Verify",
        "Batch acceptance requires Verify",
    )
    need(
        set(spec) <= {"schema", "p0", "name", "project_root", "dataset"}
        and set(opts)
        <= {
            "mode",
            "observations",
            "fixture",
            "splits",
            "artifacts",
            "protocol",
            "fixture_weights",
            "validation_receipt",
            "conditions",
            "operation",
        },
        "Unexpected batch overrides",
    )
    need(
        len({"fixture", "observations"} & opts.keys()) <= 1
        and len(opts["splits"]) == 1,
        "Expected one source and one split",
    )
    split = opts["splits"][0]
    root = (config.parent / spec["project_root"]).resolve()
    cfg = yaml.safe_load((config.parent / spec["dataset"]).read_bytes())
    factory = audit_factory(cfg["adapter"])
    factory.validate_config(cfg)
    matrix = matrix_config(root, factory)
    if not {"fixture", "observations"}.intersection(opts):
        from .research import independent

        # 原包加权请求在读取名册前拦截，只记录适用门槛，不填实得片段数。
        requested = scope(split, request["experiments"], 0, matrix)
        report["gates"] = gates(requested, "special" in request)
        if report["gates"]["real_b2"] != "not_applicable" and not opts.get(
            "validation_receipt"
        ):
            report["gates"].update(
                real_b2="not_provided", real_validation="not_provided"
            )
        independent(requested["conditions"], opts)
    source = (
        RegisteredObservations(config.parent, opts, cfg)
        if "observations" in opts
        else factory(cfg, root, config.parent, opts)
    )
    need(
        source.synthetic == bool({"fixture", "observations"} & opts.keys()),
        "Source domain mismatch",
    )
    if source.synthetic and "validation_receipt" in opts:
        raise ValueError("Synthetic sources cannot consume B2 receipts")
    members = sorted(source.members())
    need(members and len(set(members)) == len(members), "Invalid registered roster")
    plan = scope(split, request["experiments"], len(members), matrix)
    if not source.synthetic:
        need(
            len(members) == plan["protocol_clips"],
            "Incomplete registered Verify roster",
        )
        from . import b2

        if b2.weighted(plan["conditions"]):
            report["gates"].update(
                real_b2="verification_failed", real_validation="verification_failed"
            )
            _, report["b2"], _ = b2.verified(
                source,
                config.parent / spec["dataset"],
                config.parent / opts["validation_receipt"],
            )

    rng = protocol(
        config.parent / opts["protocol"], clean_only=plan["conditions"] == ["C0"]
    )
    return (
        (root / opts.get("artifacts", "artifacts")).resolve(),
        members,
        plan,
        rng,
    )


ERRORS = (
    OSError,
    TypeError,
    IndexError,
    ValueError,
    KeyError,
    yaml.YAMLError,
    BadZipFile,
    EOFError,
    zlib.error,
)


def execute(config: Path, path: Path, preview: bool, restore=False, *, command=None):
    from .research import verify_guard

    config = config.resolve()
    folder = config.parent / "workdir" / "inputs" / "batch" / str(time_ns())
    folder.mkdir(parents=True)
    code = {
        name: sha(Path(__file__).with_name(name))
        for name in (
            "batch.py",
            "batch_evidence.py",
            "batch_records.py",
            "batch_stats.py",
            "build.py",
        )
    }
    report: dict = dict(
        entry="atsr-inputs",
        time=now(),
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
        ),
        mode="Verify",
        implementation=code,
        ok=False,
        state="blocked",
        formal=False,
        scope="unverified",
        command=sys.argv if command is None else command,
        operation="plan" if preview else "restore" if restore else "verify",
        actual=None,
    )
    try:
        # 先记录能读到的请求和配置摘要。配置不可读时也保留请求。
        try:
            config_data = config.read_bytes()
            report["config_sha256"] = sha256(config_data).hexdigest()
        except OSError as exc:
            config_error = exc
            config_data = None
        request_data = path.read_bytes()
        report["request_sha256"] = sha256(request_data).hexdigest()
        request = json.loads(request_data)
        need(
            isinstance(request, dict)
            and set(request) <= {"experiments", "receipts", "special", "evidence"},
            "Unknown request field",
        )
        json.dumps(request, allow_nan=False)
        report["request"] = request
        if config_data is None:
            raise config_error
        spec = yaml.safe_load(config_data)
        need(
            isinstance(spec, dict) and isinstance(spec.get("p0"), dict),
            "Expected a p0 mapping",
        )
        # YAML 可隐式产生日期等非 JSON 类型。发布前按回执写入规则核对完整配置。
        try:
            encoded = json.dumps(
                spec, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2
            ).encode("utf-8")
            need(json.loads(encoded) == spec, "Expected string keys in JSON config")
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Batch configuration must be JSON serializable") from exc
        opts = spec["p0"]
        need(opts.get("mode") == "Verify", "Batch acceptance requires Verify")
        # 锁与本次配置快照必须指向同一共享目录，失败只写实验侧回执。
        shared = (
            config.parent / spec["project_root"] / opts.get("artifacts", "artifacts")
        ).resolve()
        with verify_guard(config, None) as guard:
            need(
                guard is not None
                and Path(guard.lock_file) == shared / "Verify" / "recovery.lock",
                "Changed Verify lock directory",
            )
            sources = {"fixture", "observations"}.intersection(opts)
            if len(sources) == 1:
                report["scope"] = "synthetic-Verify"
            elif not sources and "splits" in opts and "dataset" in spec:
                report["scope"] = "registered-Verify"
            root, members, plan, rng = configuration(config, spec, request, report)
            report.update(
                plan=plan,
                protocol=rng,
                config=spec,
                max_attempts=plan["max_attempts"],
                gates=gates(plan, "special" in request),
                upstream=[],
            )
            if "b2" in report:
                report["gates"].update(real_b2="frozen", real_validation="checked")
                report["gates"]["formal_gaps"] = [
                    k for k in report["gates"]["formal_gaps"] if not k.startswith("B2-")
                ]
            report["evidence"] = catalog(
                path.parent / request["evidence"] if "evidence" in request else None
            )
            if "b2" in report:
                for key in ("B2-decision", "B2-freeze", "B2-validation"):
                    report["evidence"]["cases"][key].update(
                        state="verified",
                        scope=report["scope"],
                        check="B2 dependency only: decision, training estimate and fixed validation",
                    )
            if preview:
                report.update(ok=True, state="planned")
            else:
                verify(config, path, root, members, report, folder)
    except ERRORS as exc:
        report.update(
            failure=str(exc),
            action="blocked; restore and reverify",
            first_difference=str(exc),
        )
    if "gates" in report:
        gate = report["gates"]
        cases = report.get("evidence", {}).get("cases", {})
        gate["not_run"] = [
            k
            for k in gate["required_cases"]
            if cases.get(k, {}).get("state", "not_run") == "not_run"
        ]
        gate["indexed_only"] = [
            k
            for k in gate["required_cases"]
            if cases.get(k, {}).get("state") == "indexed"
        ]
    out = folder / (fingerprint(report) + ".json")
    save(out, report)
    print(out)
    if not report["ok"]:
        raise SystemExit(2)


def group_experiments(plan, rows):
    prior: set[str] = set()
    experiments: dict[str, dict] = {}
    for experiment in plan["experiments"]:
        ids = [
            r["input_id"] for r in rows if r["condition"] in experiment["conditions"]
        ]
        need(len(ids) == experiment["expected_records"], "Experiment coverage differs")
        experiments[experiment["experiment"]] = dict(
            members=ids, records=len(ids), reused=len(prior.intersection(ids))
        )
        prior.update(ids)
    if {"1.3A", "2.3A2"} <= experiments.keys():
        a, b = experiments["1.3A"], experiments["2.3A2"]
        b["reused_from_1.3A"] = len(set(a["members"]) & set(b["members"]))
    return dict(records=len(rows), versions=plan["versions"], experiments=experiments)


def publish(root, body, report, folder):
    archive = folder
    from .acceptance import compare
    from .dependencies import digest

    folder = root / "Verify/batches"
    folder.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(body)
    file = folder / (identity + ".json")
    pointer = folder / (identity + ".ref")
    need(file.resolve() == file and pointer.resolve() == pointer, "Invalid batch path")
    entry = dict(id=identity, sha256=digest(body))
    exists = file.exists() or pointer.exists()
    restoring = report["operation"] == "restore"
    if exists or restoring:
        compare("batch pointer", read(pointer), entry)
        compare("pointer digest", sha(pointer), digest(entry))
        if restoring:
            from shutil import copyfile

            recovery = dict(state="intact", backup=None)
            report["recovery"] = recovery
            if not file.exists() or sha(file) != entry["sha256"]:
                prior = sha(file) if file.exists() else "missing"
                recovery.update(state="blocked", actual=prior, expected=entry["sha256"])
                if file.exists():
                    target = archive / (file.stem + ".damaged")
                    copyfile(file, target)
                    compare("backup", sha(target), prior)
                    recovery.update(backup=str(target))
                save(file, body)
                compare("restored", sha(file), entry["sha256"])
                recovery.update(state="restored")

        compare("batch", read(file), body)
        compare("batch digest", sha(file), entry["sha256"])
    else:
        save(file, body)
        compare("published digest", sha(file), entry["sha256"])
        save(pointer, entry)
    return dict(entry, path=str(file)), exists


def verify(config, path, root, members, report, folder):
    from .batch_records import collect, check_reference
    from .batch_stats import audit, distribution
    from .dependencies import documents

    plan = report["plan"]
    request = report["request"]
    refs = request.get("receipts")
    need(isinstance(refs, list) and refs, "Supply registered generation receipts")
    bases = []

    expected = {
        (*clip, c, draw) for clip in members for c, draw in versions(plan["conditions"])
    }
    checked: set = set()
    blocked: set = set()
    failures = []
    requested = [(item, False) for item in dict.fromkeys(refs)]
    if "special" in request:
        requested.append((request["special"], True))
        expected.update((*clip, "C14", d) for clip in members for d in (1, 2, 3))
    for item, special in requested:
        entry = dict(receipt=item, special=special, checked=[], blocked=[], errors=[])
        report["upstream"].append(entry)
        try:
            ref = path.parent / item
            base, link = check_reference(
                config,
                root,
                ref,
                members,
                ["C14"] if special else plan["conditions"],
                report["protocol"],
                entry,
                special=special,
            )
            entry.update(
                acceptance=link,
                stage=base["stage"],
                versions=base["versions"],
                verifier=base["implementation"],
                receipt=str(ref.resolve()),
            )
            if special:
                if not entry["errors"]:
                    report["special"] = dict(
                        binding=link["binding"],
                        sha256=link["sha256"],
                        records=len(base["inputs"]),
                        protocol=base["versions"]["protocol"],
                        validation_evidence=report["scope"] == "registered-Verify",
                        quantitative_versions=0,
                    )
            else:
                bases.append(base)
        except ERRORS as exc:
            entry["errors"].append(str(exc))
        checked.update(entry["checked"])
        blocked.update(entry["blocked"])
        failures.extend(entry["errors"])
    checked -= blocked
    report["scan"] = dict(
        checked=sorted(checked),
        blocked=sorted(blocked),
        not_checked=sorted(expected - checked - blocked),
    )
    report["gates"]["missing_conditions"] = sorted({k[3] for k in expected - checked})
    if failures:
        raise ValueError(failures[0])
    rows, originals, sparse, pairs = collect(
        bases, members, versions(plan["conditions"])
    )
    if "special" in request:
        need(base["sources"] == originals, "Special source differs")
    body = dict(
        scope=report["scope"],
        formal=False,
        split=plan["split"],
        protocol=report["protocol"],
        inputs=rows,
        originals=originals,
        pairs=pairs,
        # 整批封存记录留在复验回执。输入身份只依赖当前范围实际使用的明细。
        bindings={
            relative: checksum
            for base in bases
            for _, relative, _, checksum in documents(base)
        },
        source_versions={
            k: bases[0]["versions"][k]
            for k in ("dataset_sha256", "reader", "source_reader_sha256")
        },
    )
    if "b2" in report:
        weighted = [b for b in bases if "b2" in b]
        need(
            weighted and all(b["b2"] == report["b2"] for b in weighted),
            "Missing or different B2 registration",
        )
        body["b2"] = report["b2"]
    body["audit"] = audit(originals, sparse)
    body["distribution"] = (
        distribution(members, plan["conditions"], sparse["off_id"].values())
        if plan["split"] == "test"
        else None
    )
    report["actual"] = group_experiments(plan, rows)
    record_checks(report, body)
    check_coverage(report, body)
    body["implementation"] = report["implementation"]
    report["batch"], report["revalidated"] = publish(root, body, report, folder)
    report["gates"]["verify_gaps"].remove("publication")
    report.update(state="verified", ok=True)
