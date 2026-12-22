"""合成 Verify 完整轮边界。先写至独立目录，最后原子发布唯一指针。"""

from copy import deepcopy
from io import BytesIO
from uuid import uuid4
import math
import re
import torch

from utils.io import need, save, sha
from .inputs.build import fingerprint
from .mpgcn_fixed_validation import digest
from .pad_contract import checked_bytes, checked_json
from .predict.mpgcn_probe import Trial, identity
from .scoring.mpgcn_validation import verify_rows, count


class Interrupted(RuntimeError):
    """仅表示演练中按预定阶段触发的失败。"""


def store(path, state, stop):
    buffer = BytesIO()
    torch.save(state, buffer)
    data = buffer.getvalue()
    with path.open("xb") as stream:
        stream.write(data[: len(data) // 2])
        stop()
        stream.write(data[len(data) // 2 :])
    return sha(path)


def review(meta, epoch, order, steps, predictions):
    p = meta["schedule"]
    n = meta["data"]["n"]
    b = n // p["steps"]
    need(
        len(steps) == p["steps"]
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(n)),
        f"Round {epoch}: sampler coverage",
    )
    for j, row in enumerate(steps):
        s = (epoch - 1) * p["steps"] + j
        expected = p["base"] * (
            s / p["warmup"]
            if s < p["warmup"]
            else (
                1 + math.cos(math.pi * (s - p["warmup"]) / (p["total"] - p["warmup"]))
            )
            / 2
        )
        need(
            type(row["step"]) is int
            and row["step"] == s
            and fingerprint(row["members"]) == fingerprint(order[j * b : (j + 1) * b])
            and math.isfinite(row["loss"])
            and abs(row["lr"] - expected) <= 1e-15,
            f"Round {epoch}: step {s} order, loss or schedule",
        )
    sizes = p["validation"]
    keys = [f"probe/{i}" for i in range(sum(sizes))]
    verify_rows(predictions, dict(classes=meta["classes"], sizes=sizes), keys)
    # 只有完整封存通过核对后才关联探针的合成真值。
    counts = count(predictions["rows"], [0] * len(keys), sizes)
    return dict(
        epoch=epoch,
        steps=fingerprint(steps),
        order=fingerprint(order),
        predictions=fingerprint(predictions),
        **counts,
    )


def winner(ledger):
    return max(ledger, key=lambda row: row["correct"])


def validate(state, best, meta, ledger):
    binding = fingerprint(meta)
    need(
        state["identity"] == binding == best["identity"], "Checkpoint identity mismatch"
    )
    need(
        fingerprint(state["ledger"]) == fingerprint(ledger)
        and ledger
        and [r["epoch"] for r in ledger] == list(range(1, len(ledger) + 1)),
        "Invalid ledger",
    )
    need(
        type(state["epoch"]) is int
        and state["epoch"] == len(ledger)
        and type(state["step"]) is int
        and state["step"]
        == len(ledger) * meta["schedule"]["steps"]
        == state["scheduler"]["last_epoch"],
        "Wrong completed steps",
    )
    row = winner(ledger)
    need(
        best["epoch"] == row["epoch"]
        and best["correct"] == row["correct"]
        and digest(best["model"]) == row["model"],
        "Historical best differs",
    )
    end = ledger[-1]
    for k in ("model", "optimizer", "scheduler", "rng"):
        need(digest(state[k]) == end[k], f"Committed {k} differs")


def attempt(root, value):
    need(
        isinstance(value, str) and re.fullmatch("[a-f0-9]{32}", value),
        "Invalid attempt key",
    )
    return root / value


def read_boundary(root, pointer, meta):
    need(pointer["identity"] == fingerprint(meta), "Wrong run, config or environment")
    folder = attempt(root, pointer["attempt"])
    files = pointer["files"]
    need(
        set(files) == {"ledger.json", "latest.pt", "best.pt"},
        "Missing checkpoint files",
    )
    ledger = checked_json(folder / "ledger.json", files["ledger.json"])
    need(
        len(ledger) == pointer["epoch"] and ledger[-1]["attempt"] == pointer["attempt"],
        "Wrong ledger boundary",
    )

    def load(name):
        raw = checked_bytes(folder / name, files[name])
        return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)

    state, best = load("latest.pt"), load("best.pt")
    validate(state, best, meta, ledger)
    return state, best


def inspect_round(root, meta, row):
    folder = attempt(root, row["attempt"])
    doc = checked_json(folder / "train.json", row["train_file"])
    pred = checked_json(folder / "validation.json", row["validation_file"])
    for data in (doc, pred):
        need(
            data["identity"] == fingerprint(meta) and data["epoch"] == row["epoch"],
            "Foreign or misaligned epoch",
        )
    stats = review(meta, row["epoch"], doc["sample"], doc["steps"], pred["output"])
    need(
        fingerprint(stats) == fingerprint({k: row[k] for k in stats}),
        "Epoch evidence differs",
    )
    return doc["steps"]


def check_history(root, anchor, meta, ledger):
    """沿提交链核对现存文件，不创建模型，也不消耗任何随机数。"""
    link = anchor
    for row in reversed(ledger):
        folder = attempt(root, row["attempt"])
        commit = checked_json(folder / "commit.json", link)
        need(
            commit["identity"] == fingerprint(meta)
            and commit["attempt"] == row["attempt"]
            and commit["epoch"] == row["epoch"],
            "Wrong committed epoch",
        )
        for file in ("ledger.json", "latest.pt", "best.pt"):
            checked_bytes(folder / file, commit["files"][file])
        checked_bytes(folder / "train.json", row["train_file"])
        checked_bytes(folder / "validation.json", row["validation_file"])
        link = commit["previous"]
    need(link == "", "Missing recovery boundary")
    checked_json(root / "current.json", anchor)


def guard(root, trial):
    need(
        fingerprint(trial.meta) == fingerprint(identity(trial.meta["run"])),
        "Changed execution context",
    )
    if trial.anchor:
        ptr = checked_json(root / "current.json", trial.anchor)
        state, best = read_boundary(root, ptr, trial.meta)
        current = trial.state()
        for field, value in state.items():
            need(
                digest(current[field]) == digest(value),
                f"Live {field} differs from complete boundary",
            )
        need(digest(trial.best) == digest(best), "Live historical best differs")
        check_history(root, trial.anchor, trial.meta, state["ledger"])
    else:
        need(
            not trial.ledger and not (root / "current.json").exists(),
            "Unregistered boundary",
        )


def restart(root, anchor, meta):
    need(
        fingerprint(meta) == fingerprint(identity(meta["run"])),
        "Changed recovery context",
    )
    ptr = checked_json(root / "current.json", anchor)
    state, best = read_boundary(root, ptr, meta)
    check_history(root, anchor, meta, state["ledger"])
    for row in state["ledger"]:
        inspect_round(root, meta, row)
    trial = Trial(meta)
    trial.net.load_state_dict(best["model"], strict=True)
    need(
        digest(trial.net.state_dict()) == digest(best["model"]),
        "Best model reload failed",
    )
    trial.net.load_state_dict(state["model"], strict=True)
    trial.opt.load_state_dict(state["optimizer"])
    trial.clock.load_state_dict(state["scheduler"])
    trial.restore_rng(state["rng"])
    trial.ledger = state["ledger"]
    trial.best = best
    trial.anchor = anchor
    need(digest(trial.state()) == digest(state), "Reloaded state mismatch")
    return trial


def advance(root, trial, fault=None):
    folder = attempt(root, uuid4().hex)
    folder.mkdir()
    try:
        guard(root, trial)
        return publish(root, trial, folder, fault)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
        if not isinstance(exc, Interrupted):
            save(
                folder / "failure.json",
                dict(
                    stage="boundary",
                    complete=False,
                    previous=trial.anchor,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
        raise


def publish(root, trial, folder, fault):
    meta = trial.meta
    epoch = trial.epoch + 1
    pointer = root / "current.json"
    header = dict(identity=fingerprint(meta), epoch=epoch)

    def stop(stage, partial=None):
        if fault == stage:
            save(
                folder / "failure.json",
                dict(
                    **header,
                    stage=stage,
                    complete=False,
                    previous=getattr(trial, "anchor", None),
                    partial=partial,
                ),
            )
            raise Interrupted(folder.name)

    steps = trial.train_epoch(lambda rows: stop("training", rows))
    save(folder / "train.json", dict(**header, sample=trial.order, steps=steps))
    output = trial.validate(lambda rows: stop("validation", rows))
    save(folder / "validation.json", dict(**header, output=output))
    train_file = sha(folder / "train.json")
    validation_file = sha(folder / "validation.json")
    sealed = checked_json(folder / "validation.json", validation_file)
    need(sealed == dict(**header, output=output), "Written validation changed")
    stats = review(meta, epoch, trial.order, steps, sealed["output"])
    current = trial.state()
    row = dict(
        **stats,
        attempt=folder.name,
        train_file=train_file,
        validation_file=validation_file,
        **{k: digest(current[k]) for k in ("model", "optimizer", "scheduler", "rng")},
    )
    trial.ledger.append(row)
    save(folder / "ledger.json", trial.ledger)
    stop("ledger")
    improved = winner(trial.ledger) is row
    if improved:
        trial.best = dict(
            **header, correct=row["correct"], model=deepcopy(current["model"])
        )
    files = {"ledger.json": sha(folder / "ledger.json")}
    files["latest.pt"] = store(
        folder / "latest.pt", trial.state(), lambda: stop("checkpoint")
    )
    files["best.pt"] = store(
        folder / "best.pt", trial.best, lambda: stop("new_best") if improved else None
    )
    ptr = dict(**header, attempt=folder.name, files=files, previous=trial.anchor)
    stored, best = read_boundary(root, ptr, meta)
    need(
        digest(trial.state()) == digest(stored) and digest(trial.best) == digest(best),
        "Live state changed before commit",
    )
    if trial.anchor:
        check_history(root, trial.anchor, meta, trial.ledger[:-1])
    else:
        need(not pointer.exists(), "Competing initial boundary")
    inspect_round(root, meta, row)
    need(not fault, "Requested interruption was not reached")
    save(folder / "commit.json", ptr)
    save(pointer, ptr)
    trial.anchor = sha(pointer)
    return trial.anchor
