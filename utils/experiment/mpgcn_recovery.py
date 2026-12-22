"""V11–12。单独进程执行中断与恢复。只接受内部生成的合成试验。"""

from copy import deepcopy
import multiprocessing as mp
import os

from utils.io import need, read, save, sha
from . import mpgcn_boundary as storage
from .inputs.build import fingerprint
from .mpgcn_updates import seeded
from .mpgcn_fixed_validation import digest
from .pad_contract import checked_json
from .predict.mpgcn_probe import Trial, identity


END = 20
FAULTS = (
    (6, "training"),
    (20, "validation"),
    (20, "ledger"),
    (20, "checkpoint"),
    (20, "new_best"),
)
STATE_FIELDS = (
    "rng",
    "step",
    "best",
    "best_record",
    "ledger",
    "parameters",
    "buffers",
    "optimizer",
    "scheduler",
)
CONTEXT_FIELDS = ("run", "mode", "data", "config", "code", "environment")


def reject_corruption(root, anchor, meta, field):
    """仅在解封后的独立内存副本注入单处错误，原件及文件摘要均不改写。"""
    ref = checked_json(root / "current.json", anchor)
    state, best = storage.read_boundary(root, ref, meta)
    ledger = deepcopy(state["ledger"])
    if field == "rng":
        state["rng"]["sampler"][0] ^= 1
    elif field == "step":
        state["step"] += 1
    elif field == "ledger":
        state["ledger"][0]["correct"] += 1
    elif field == "best":
        best["model"]["weight"].add_(1)
    elif field == "best_record":
        best["correct"] += 1
    elif field == "parameters":
        state["model"]["weight"].add_(1)
    elif field == "buffers":
        state["model"]["running"].add_(1)
    elif field == "optimizer":
        state["optimizer"]["state"][0]["momentum_buffer"].add_(1)
    elif field == "scheduler":
        state["scheduler"]["_last_lr"][0] += 0.01
    else:
        raise ValueError("Unknown injection")
    try:
        storage.validate(state, best, meta, ledger)
    except ValueError as exc:
        return str(exc)
    raise ValueError(f"Accepted changed {field}")


def negatives(root, anchor, meta):
    failures = {k: reject_corruption(root, anchor, meta, k) for k in STATE_FIELDS}
    for field in CONTEXT_FIELDS:
        try:
            storage.restart(root, anchor, {**meta, field: "unrelated"})
        except ValueError as exc:
            failures[field] = str(exc)
        else:
            raise ValueError(f"Accepted wrong {field}")
    restored = storage.restart(root, anchor, meta)
    need(restored.epoch == END, "Negative probe affected original")
    return failures


def stage(root, meta, prior, target, fault):
    with seeded():
        need(identity(meta["run"]) == meta, "Worker context differs")
        trial = storage.restart(root, prior, meta) if prior else Trial(meta)
        result = dict(
            pid=os.getpid(),
            started=trial.epoch,
            prior=prior,
            previous_best=trial.best.get("epoch"),
            target=target,
            fault=fault,
        )
        while trial.epoch < target - int(fault is not None):
            storage.advance(root, trial)
        if fault:
            anchor = trial.anchor
            try:
                storage.advance(root, trial, fault)
            except storage.Interrupted as exc:
                folder = storage.attempt(root, str(exc))
                need(
                    sha(root / "current.json") == anchor
                    and not (folder / "commit.json").exists(),
                    "Partial round published",
                )
                result.update(
                    failed_attempt=folder.name,
                    reason_sha256=sha(folder / "failure.json"),
                )
            else:
                raise ValueError("Expected an interrupted epoch")
        result["anchor"] = trial.anchor
        save(root / f"stage-{fault or 'complete'}.json", result)


def execute(root, meta, interrupt):
    root.mkdir()
    prior = None
    stages = []
    phases = (*FAULTS, (END, None)) if interrupt else ((END, None),)
    for target, fault in phases:
        args = (root, meta, prior, target, fault)
        if interrupt:
            worker = mp.get_context("spawn").Process(target=stage, args=args)
            worker.start()
            worker.join()
            need(
                worker.exitcode == 0,
                f"Recovery worker failed: {fault} ({worker.exitcode})",
            )
        else:
            stage(*args)
        item = read(root / f"stage-{fault or 'complete'}.json")
        need(
            item["prior"] == prior
            and item["fault"] == fault
            and item["target"] == target,
            "Unexpected worker result",
        )
        prior = item["anchor"]
        stages.append(item)
    return dict(identity=meta, anchor=prior, stages=stages)


def check_faults(root, stages, history, rows, meta):
    need(len(stages) == len(FAULTS) + 1, "Missing failure cases")
    previous = None
    start = 0
    for report, (target, fault) in zip(stages, (*FAULTS, (END, None)), strict=True):
        saved = read(root / f"stage-{fault or 'complete'}.json")
        need(
            fingerprint(report) == fingerprint(saved)
            and report["started"] == start
            and report["previous_best"] == (history[start]["best"] if start else None)
            and report["prior"] == previous
            and report["target"] == target
            and report["fault"] == fault,
            "Incorrect restart boundary",
        )
        start = target - int(fault is not None)
        previous = history[start]["anchor"]
        need(report["anchor"] == previous, "Unexpected complete pointer")
        if not fault:
            continue
        folder = storage.attempt(root, report["failed_attempt"])
        failure = checked_json(folder / "failure.json", report["reason_sha256"])
        need(
            failure["previous"] == previous
            and failure["complete"] is False
            and failure["stage"] == fault
            and failure["epoch"] == target
            and not (folder / "commit.json").exists(),
            "Wrong failure evidence",
        )
        need(failure["identity"] == fingerprint(meta), "Failure from another run")
        retry = storage.attempt(root, rows[target - 1]["attempt"])
        if fault == "training":
            expected = read(retry / "train.json")["steps"][:1]
        elif fault == "validation":
            expected = read(retry / "validation.json")["output"]["rows"][
                : meta["schedule"]["validation"][0]
            ]
        else:
            expected = None
        need(
            fingerprint(failure["partial"]) == fingerprint(expected),
            "Partial step or validation differs",
        )
        if fault != "training":
            need(
                sha(folder / "train.json") == rows[target - 1]["train_file"],
                "Interrupted training diverged",
            )
        if fault not in ("training", "validation"):
            need(
                sha(folder / "validation.json") == rows[target - 1]["validation_file"],
                "Interrupted validation diverged",
            )
            ledger = read(folder / "ledger.json")
            need(
                len(ledger) == target
                and ledger[-1]["attempt"] == folder.name
                and fingerprint(ledger[:-1]) == fingerprint(rows[: target - 1])
                and fingerprint({**ledger[-1], "attempt": retry.name})
                == fingerprint(rows[target - 1]),
                "Incomplete ledger differs",
            )
        if fault in ("checkpoint", "new_best"):
            file = folder / ("latest.pt" if fault == "checkpoint" else "best.pt")
            need(
                0 < file.stat().st_size < history[target]["latest_bytes"]
                if fault == "checkpoint"
                else 0 < file.stat().st_size < history[target]["best_bytes"],
                "Missing partial snapshot",
            )


def history(root, record):
    meta = record["identity"]
    restored = storage.restart(root, record["anchor"], meta)
    need(restored.epoch == END, "Incomplete synthetic history")
    anchor = record["anchor"]
    result = {}
    for row in reversed(restored.ledger):
        folder = storage.attempt(root, row["attempt"])
        commit = checked_json(folder / "commit.json", anchor)
        state, best = storage.read_boundary(root, commit, meta)
        e = row["epoch"]
        need(
            state["epoch"] == e
            and fingerprint(state["ledger"]) == fingerprint(restored.ledger[:e]),
            f"Epoch {e}: history changed",
        )
        result[e] = dict(
            anchor=anchor,
            best=best["epoch"],
            best_model=digest(best["model"]),
            latest_bytes=(folder / "latest.pt").stat().st_size,
            best_bytes=(folder / "best.pt").stat().st_size,
        )
        anchor = commit["previous"]
    need(anchor == "", "Unexpected initial state")
    return result, restored.ledger


def compare(out, continuous, resumed):
    href, ref = history(out / "continuous", continuous)
    h, rows = history(out / "interrupted", resumed)
    check_faults(out / "interrupted", resumed["stages"], h, rows, resumed["identity"])
    need(
        h[19]["best"] == 18
        and h[20]["best"] == 20
        and h[19]["best_model"] != rows[18]["model"],
        "Missing distinct historical best or new best",
    )
    summary = []
    for left, right in zip(ref, rows, strict=True):
        e = left["epoch"]
        # 运行身份和物理位置独立。数值、各步、随机流及评分账本逐轮相同。
        ignore = {"attempt", "train_file", "validation_file"}
        for field in left.keys() - ignore:
            need(
                fingerprint(left[field]) == fingerprint(right[field]),
                f"Epoch {e}: {field} differs",
            )
        need(
            href[e]["best_model"] == h[e]["best_model"]
            and href[e]["best"] == h[e]["best"],
            f"Epoch {e}: best snapshot differs",
        )
        summary.append(
            dict(
                epoch=e,
                correct=right["correct"],
                best=h[e]["best"],
                latest=right["model"],
                best_model=h[e]["best_model"],
                steps=right["steps"],
                rng=right["rng"],
                predictions=right["predictions"],
            )
        )
    checks = []
    for e in (6, 20):
        before, after = [
            storage.inspect_round(out / name, entry["identity"], row)[0]
            for name, entry, row in (
                ("continuous", continuous, ref[e - 1]),
                ("interrupted", resumed, rows[e - 1]),
            )
        ]
        need(
            before == after
            and (e != 6 or (after["step"] == 850 and after["lr"] == 0.1)),
            f"Epoch {e}: next batch differs",
        )
        checks.append(dict(epoch=e, continuous=before, restarted=after))
    return dict(
        epochs=summary, next_batches=checks, all_equal=True, formal_eligible=False
    )


def verify(*, out):
    with seeded():
        plain = execute(out / "continuous", identity(out.name + "-continuous"), False)
        resumed = execute(
            out / "interrupted", identity(out.name + "-interrupted"), True
        )
    with seeded():
        result = compare(out, plain, resumed)
        blocked = negatives(out / "interrupted", resumed["anchor"], resumed["identity"])
    return dict(
        continuous=plain, interrupted=resumed, comparison=result, blocked=blocked
    )


def review(source, *, receipt_sha256, out=None):
    doc = checked_json(source.absolute(), receipt_sha256)
    need(
        doc["ok"] is True
        and doc["entry"] == "--mpgcn-recovery"
        and doc["scope"] == "synthetic"
        and doc["mode"] == "Verify"
        and doc["formal"] is False,
        "Not a synthetic recovery rehearsal",
    )
    with seeded():
        plain, restored = doc["continuous"], doc["interrupted"]
        need(plain["identity"]["run"] != restored["identity"]["run"], "Duplicate run")
        result = compare(source.absolute().parent, plain, restored)
        need(
            fingerprint(result) == fingerprint(doc["comparison"]),
            "Comparison report differs",
        )
        blocked = negatives(
            source.absolute().parent / "interrupted",
            restored["anchor"],
            restored["identity"],
        )
        need(
            fingerprint(blocked) == fingerprint(doc["blocked"]),
            "Changed rejection results",
        )
    return dict(
        receipt_sha256=receipt_sha256, comparison=result, blocked=blocked, updates=0
    )
