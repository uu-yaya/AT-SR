"""合成 Verify 的按需恢复。先列出差异，再整体复查，失败时保留旧件。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
import os
import shutil
from zipfile import BadZipFile

import numpy as np

from utils.io import read, save, sha, need
from .build import fingerprint
from . import acceptance, dependencies
from .reconstruction import rebuild_batch, verify_arrays, verify_batch
from .verify_replay import load_reference
from .dependencies import describe

ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, BadZipFile, EOFError)


class Repairs:
    def __init__(self, root, folder, temp, report):
        self.root = root
        self.folder = folder
        self.temp = temp
        self.report = report
        self.changes: dict = {}
        self.affected: set = set()

    def path(self, relative):
        path = self.root / relative
        need(
            not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
            and Path(relative).parts[0] == "Verify"
            and path.resolve() == path,
            f"Unsafe working copy: {relative}",
        )
        return path

    def replace(self, relative, write, reason, expected):
        if relative in self.changes:
            return
        path = self.path(relative)
        before = sha(path) if path.exists() else None
        backup = self.folder / "before" / relative
        if before:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, backup)
            need(sha(backup) == before, "Working copy changed during backup")
        self.report["differences"].append(
            dict(
                file=relative,
                expected=expected,
                actual=before,
                difference=str(reason),
                backup=str(backup) if before else None,
            )
        )
        candidate = self.temp / relative
        candidate.parent.mkdir(parents=True, exist_ok=True)
        write(candidate)
        need(sha(candidate) == expected, f"Reconstructed digest differs: {relative}")
        self.changes[relative] = (path, candidate, backup, before)

    def sparse(self, baseline):
        from itertools import chain

        summary = [("summary", *baseline["summary"])] if "summary" in baseline else []
        for key, relative, expected, checksum in chain(
            dependencies.documents(baseline), summary
        ):
            path = self.path(relative)
            try:
                acceptance.compare(relative, read(path), expected)
                acceptance.compare(relative, sha(path), checksum)
            except ERRORS as exc:
                self.replace(relative, lambda out: save(out, expected), exc, checksum)
                self.affected.add(key)

    def trace(self, cfg, row, obs):
        from utils.readers.registry import audit_factory
        from .reconstruction import trace_arrays

        trace = row["trace"]
        file = trace["detail"]
        checksum = trace["sha256"]
        try:
            acceptance.compare("trace", sha(self.path(file)), checksum)
        except ERRORS as exc:
            arrays = trace_arrays(audit_factory(cfg["adapter"]), row, obs)
            self.replace(
                file, lambda dest: np.savez_compressed(dest, **arrays), exc, checksum
            )
            self.affected.add(row["input_id"])

    def cache(self, row, obs, truth):
        for field, role, arrays in (
            ("observable", "observable", obs),
            ("evaluation_only", "truth", truth),
        ):
            key = row[field]
            path = self.path(key)
            digest = row["files"][role]
            try:
                verify_arrays(path, arrays, digest)
            except ERRORS as exc:
                # 按 store_clip 的字段顺序复原旧压缩文件，连同内容身份一起检查。
                order = (
                    (
                        "xy",
                        "frames",
                        "persons",
                        "anchor",
                        "observed",
                        "occupied",
                        "joint_types",
                        "ball",
                    )
                    if role == "observable"
                    else tuple(arrays)
                )

                def restore(dest):
                    np.savez_compressed(
                        dest, **{k: arrays[k] for k in order if k in arrays}
                    )
                    verify_arrays(dest, arrays, digest)

                self.replace(key, restore, exc, digest)
                self.affected.add(row["input_id"])

    def commit(self, verify):
        applied = []
        try:
            for rel, (path, candidate, backup, before) in self.changes.items():
                need(
                    (sha(path) if path.exists() else None) == before,
                    f"Concurrent change: {rel}",
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(candidate, path)
                applied.append(rel)
            verify()
        except BaseException:
            for rel in reversed(applied):
                path, candidate, backup, before = self.changes[rel]
                if before:
                    shutil.copyfile(backup, candidate)
                    os.replace(candidate, path)
                else:
                    path.unlink()
            raise
        self.report["rebuilt"] = applied


def failed_rows(config, ref):
    """失败批次的索引仅用来列举受阻项，不用来恢复工作副本。"""
    import yaml

    try:
        receipt = read(ref)
        acceptance.compare("receipt", fingerprint(receipt), ref.stem)
        spec = yaml.safe_load(config.read_bytes())
        folder = (
            config.parent
            / spec["project_root"]
            / spec["p0"].get("artifacts", "artifacts")
        ).resolve()
        entry = receipt["acceptance"]
        index = acceptance.consumers(folder / "Verify" / "accepted")[entry["binding"]]
        acceptance.compare("index sha", index["sha256"], entry["sha256"])
        return [describe(r) for r in index["rows"]]
    except ERRORS:
        return []


def load_batches(config, refs, report):
    batches = []
    failures = []
    for i, ref in enumerate(refs):
        try:
            batches.append(
                load_reference(config, ref, related=bool(i), defer_weights=True)
            )
        except ERRORS as exc:
            failures.append(str(exc))
            report["blocked"].extend(failed_rows(config, ref))
            report["differences"].append(
                dict(
                    file=str(ref),
                    expected="trusted receipt and dependencies",
                    actual=str(exc),
                    resource="acceptance",
                )
            )
    if failures:
        if batches and not dependencies.weight_change(batches, None, report):
            for src, cfg, root, base, _ in batches:
                dependencies.check_independent(
                    src, cfg, root, base, base["inputs"], report
                )
        raise ValueError(failures[0])
    return batches


def require_consumers(plan, batches, ready, report, update):
    if not plan.changes and not update:
        return
    # 同一 C13 可出现于换权前后的多个回执。只要求覆盖实际不同的输入和依赖。
    supplied = {
        r["input_id"]: dependencies.depends(r)
        for _, _, _, base, _ in batches
        for r in base["inputs"]
    }
    targets = {
        (r["source_id"], r["draw"], tuple(r["screening"]))
        for r in ready.values()
        if r["condition"] == "C4"
    }
    missing = []
    for binding, entry in acceptance.consumers(
        plan.root / "Verify" / "accepted", active=True
    ).items():
        absent = []
        for row in entry["rows"]:
            deps = dependencies.depends(row)
            if supplied.get(row["input_id"]) == deps:
                continue
            paired_control = (
                update
                and row["condition"] == "C13"
                and row.get("off_id")
                and (row["source_id"], row["draw"], tuple(row["screening"])) in targets
            )
            if paired_control or deps & plan.affected:
                absent.append(describe(row))
        if absent:
            missing.append(dict(binding=binding, inputs=absent))
    if missing:
        report["missing_receipts"] = missing
        for item in missing:
            report["blocked"].extend(item["inputs"])
        for key, row in ready.items():
            blocked = (
                (update and row["condition"] != "C13")
                or key in plan.affected
                or dependencies.depends(row) & plan.affected
            )
            report["blocked" if blocked else "reused"].append(describe(row))
        raise ValueError(
            "Missing related Verify receipts. Supply the listed bindings together"
        )


def recover(config, refs, approval, folder, report):
    batches = load_batches(config, refs, report)
    root = batches[0][2]
    need(all(b[2] == root for b in batches), "Mixed artifact roots")
    with TemporaryDirectory(dir=root / "Verify") as tmp:
        plan = Repairs(root, folder, Path(tmp), report)
        update = dependencies.weight_change(batches, approval, report)
        ready = {}
        selections = {}
        for src, cfg, _, baseline, _ in batches:
            plan.sparse(baseline)
            selections.update(baseline["sparse"]["off_id"])
            for row, _, obs, truth in rebuild_batch(
                src, cfg, root, baseline, mode="Verify", from_seal=True
            ):
                ready[row["input_id"]] = row
                plan.cache(row, obs, truth)
                if "trace" in row:
                    plan.trace(cfg, row, obs)

        def verify():
            for src, cfg, _, baseline, _ in batches:
                dependencies.confirm(root, baseline)
                verify_batch(src, cfg, root, baseline, mode="Verify")
            report["pairs"] = dependencies.compare_pairs(ready.values(), selections)

        require_consumers(plan, batches, ready, report, update)
        need(
            not (update and plan.changes),
            "Repair existing files before upgrading weights",
        )
        plan.commit(verify)
        for key, row in ready.items():
            touched = (
                key in plan.affected
                or dependencies.depends(row) & plan.affected
                or row["observable"] in plan.changes
                or row["evaluation_only"] in plan.changes
            )
            if not update or row["condition"] == "C13":
                report["rechecked" if touched else "reused"].append(describe(row))
        if update:
            from .research import prepare_research

            uniform = {
                (r["source_id"], r["draw"]): r
                for r in ready.values()
                if r["condition"] == "C13"
            }
            upgrade = dict(
                approved=approval,
                prior=refs[0].stem,
                uniform=uniform,
                selections=selections,
                replace=batches[0][4]["binding"],
            )
            ref = prepare_research(config, "paired", upgrade=upgrade)
            receipt = read(ref)
            result = read(receipt["artifact"])
            report.update(
                new_generation=str(ref),
                generation=receipt["generation"],
                pairs=receipt["upgrade"]["pairs"],
                regenerated=[
                    describe(r) for r in result["inputs"] if r["condition"] != "C13"
                ],
            )
            report["reused"] = [r for r in report["reused"] if r["condition"] == "C13"]
            report["rechecked"] = [
                r for r in report["rechecked"] if r["condition"] == "C13"
            ]
            report.update(
                ok=True,
                state="upgraded",
                accepted=[receipt["acceptance"]] + [b[4] for b in batches[1:]],
            )
        else:
            report.update(
                ok=True,
                state="restored" if plan.changes else "reused",
                accepted=[b[4] for b in batches],
            )


def execute(config, refs, approval):
    config = config.resolve()
    folder = config.parent / "workdir" / "inputs" / "recover" / str(time_ns())
    folder.mkdir(parents=True)
    report: dict = dict(
        operation="recover",
        requested=[str(ref) for ref in refs],
        scope="synthetic-Verify",
        state="blocked",
        ok=False,
        blocked=[],
        rebuilt=[],
        rechecked=[],
        reused=[],
        differences=[],
    )
    try:
        recover(config, refs, approval, folder, report)
    except ERRORS as exc:
        report["failure"] = str(exc)
        handled = {
            r["input_id"] for group in ("blocked", "reused") for r in report[group]
        }
        report["blocked"].extend(
            r
            for ref in refs
            for r in failed_rows(config, ref)
            if r["input_id"] not in handled
        )
        if not report["differences"]:
            report["differences"].append(
                dict(expected="verified dependencies", actual=str(exc))
            )
    for field in ("blocked", "reused", "rechecked"):
        report[field] = list({r["input_id"]: r for r in report[field]}.values())
    blocked = {r["input_id"] for r in report["blocked"]}
    report["reused"] = [r for r in report["reused"] if r["input_id"] not in blocked]
    out = folder / (fingerprint(report) + ".json")
    save(out, report)
    print(out)
    if not report["ok"]:
        raise SystemExit(2)
