"""F08。仅在内存记录合成批次。没有真实模型、设备、优化器或执行回调。"""

from copy import deepcopy
from hashlib import sha256
from random import Random
import re
import sys

import yaml

from .preflight import digest
from .preflight_source_volleyball import fingerprint, ordered_members
from .preflight_sources import verify_view
from .preflight_volleyball import ROOT, P5, PINS

# F02 的 train/train 投影，全部有序字段（包含原始的 41 帧球与监督）。
_INPUTS = "13926cc85ebe9c06b74aff0ade30d7968c40e82eb794e3fa3fe78d7f1fa68c99"
_EPOCHS, _SIZE, _BATCH = 65, 2720, 16
_STEPS = _SIZE // _BATCH
_FILES = (
    "uv.lock",
    "utils/experiment/preflight.py",
    "utils/experiment/preflight_volleyball.py",
    "utils/experiment/preflight_sources.py",
    "utils/experiment/preflight_source_volleyball.py",
    "utils/experiment/preflight_train_events.py",
)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _header(run_id):
    _require(
        type(run_id) is str and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id),
        "Invalid run id",
    )
    raw = (ROOT / P5).read_bytes()
    _require(sha256(raw).hexdigest() == PINS[P5], "Training configuration mismatch")
    cfg = yaml.safe_load(raw)
    data = cfg["dataset_args"]
    # 不使用历史路径、GPU 列表或作者执行入口。
    _require(
        cfg["seed"] == 1
        and cfg["pretrained_path"] is None
        and cfg["model_type"] == "MPGCN"
        and cfg["dataset"] == "volleyball"
        and cfg["scheduler_args"][cfg["lr_scheduler"]]["max_epoch"] == _EPOCHS
        and data["train_batch_size"] == data["eval_batch_size"] == _BATCH
        and data["transform"] is False
        and data["ball"] is True
        and data["graph"] == "coco_ball-12"
        and data["window"] == [10, 30]
        and data["inputs"] == "JVBM",
        "Wrong direct pose and ball protocol",
    )
    members = ordered_members("train")
    _require(len(members) == len(set(members)) == _SIZE, "Training membership mismatch")
    header = dict(
        schema="atsr.preflight.synthetic.train-events.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        execution=False,
        run_id=run_id,
        code={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in _FILES},
        protocol=PINS[P5],
        split="train",
        inputs_sha256=_INPUTS,
        members_sha256=digest(members),
        path="original-pose-and-ball",
        ball_window=data["window"],
        features=data["inputs"],
        members=len(members),
        epochs=_EPOCHS,
        batch_size=_BATCH,
        seed=cfg["seed"],
        backend="python-event-recorder",
        device="none",
        precision="symbolic",
        python=sys.version.split()[0],
        actual_updates=0,
        model_calls=0,
    )
    return header, members


def _check_view(view, members):
    verify_view(view, "train", "train")
    rows = view["rows"]
    for i, row in enumerate(rows):
        _require(
            row["member"] == members[i] and row["ball_frames"][10:30] == row["frames"],
            f"Training member or ball alignment at {i}",
        )
    actual = digest([{k: fingerprint(v) for k, v in row.items()} for row in rows])
    _require(actual == _INPUTS, "Original training projection changed")


class BatchRecorder:
    """一次性内存记录器。interrupt_after 是本次调用中断前收到的批数。"""

    __slots__ = ("events", "interrupt_after")

    def __init__(self, *, interrupt_after=None):
        self.events = []
        self.interrupt_after = interrupt_after


class Interrupted(RuntimeError):
    """中断时仅交还上一个已提交边界及摘要。首轮未完成时两者均空。"""

    def __init__(self, step, receipt, pin):
        super().__init__(f"Synthetic event interruption at step {step}")
        self.receipt, self.pin = receipt, pin


def _initial(header):
    first = digest(header)
    return dict(
        epoch=0,
        steps=0,
        state_sha256=first,
        model=digest(["fresh", first]),
        buffers=digest(["buffers", first]),
        optimizer=digest(["empty", first]),
        scheduler=0,
        sampler=header["seed"],
        loader=digest(["loader", header["seed"]]),
        rng=digest(["events", header["seed"]]),
    )


def _epoch(prev, members, stub):
    """状态只由符号和局部随机流组成。每轮都从同一边界恢复三个独立流。"""
    epoch = prev["epoch"] + 1
    sampler, loader, rng = (Random(prev[k]) for k in ("sampler", "loader", "rng"))
    order = list(members)
    sampler.shuffle(order)
    _require(
        len(order) == _SIZE and set(order) == set(members),
        f"Epoch {epoch}: member coverage",
    )
    batches = []
    for i in range(_STEPS):
        step = prev["scheduler"] + i + 1
        batch = order[i * _BATCH : (i + 1) * _BATCH]
        event = dict(
            epoch=epoch,
            batch=i + 1,
            step=step,
            members=batch,
            inputs_sha256=_INPUTS,
            loader=loader.getrandbits(64),
            rng=rng.getrandbits(64),
        )
        batches.append(digest(event))
        if stub is not None:
            stub.events.append(event)
            if len(stub.events) == stub.interrupt_after:
                # 本轮尚未提交，连末批后的故障也不能把半成品交给下游。
                return None
    events = digest(batches)
    row = dict(
        epoch=epoch,
        steps=prev["steps"] + len(batches),
        previous=prev["state_sha256"],
        batches=batches,
        events_sha256=events,
        order_sha256=digest(order),
        scheduler=prev["scheduler"] + len(batches),
        sampler=sampler.getrandbits(128),
        loader=loader.getrandbits(128),
        rng=rng.getrandbits(128),
        **{
            name: digest([name, prev[name], events])
            for name in ("model", "buffers", "optimizer")
        },
    )
    return dict(**row, state_sha256=digest(row))


def _seal(header, rows):
    if not rows:
        return None, None
    receipt = dict(
        header=header,
        boundaries=rows,
        committed_epoch=len(rows),
        planned_events=rows[-1]["steps"],
        latest_sha256=rows[-1]["state_sha256"],
    )
    return receipt, digest(receipt)


def _checked(receipt, pin, header, members):
    """先验受控侧摘要，再从零复核每个边界。复核不产生记录器事件。"""
    _require(
        type(receipt) is dict and type(pin) is str and digest(receipt) == pin,
        "Missing or mismatched external receipt pin",
    )
    _require(
        digest(receipt.get("header")) == digest(header),
        "Wrong run, configuration, membership or backend",
    )
    rows = receipt.get("boundaries")
    _require(
        type(rows) is list and 1 <= len(rows) <= _EPOCHS, "Incomplete epoch series"
    )
    prev = _initial(header)
    for i, row in enumerate(rows, 1):
        expected = _epoch(prev, members, None)
        _require(
            type(row) is dict and digest(row) == digest(expected),
            f"Epoch {i}: incomplete or changed events or state",
        )
        prev = expected
    _require(
        _seal(header, rows)[1] == pin, "Wrong latest committed boundary or extra fields"
    )
    return rows


def rehearse(view, *, run_id, stub, through=65, resume=None, resume_pin=None):
    """使用 F02 的合成训练视图演练到指定轮。恢复凭据必须成对提供。"""
    _require(
        type(stub) is BatchRecorder and type(stub.events) is list and not stub.events,
        "Expected a fresh synthetic BatchRecorder only",
    )
    _require(type(through) is int and 1 <= through <= _EPOCHS, "Invalid target epoch")
    _require(
        (resume is None) == (resume_pin is None),
        "Need receipt and external pin together",
    )
    header, members = _header(run_id)
    rows = (
        []
        if resume is None
        else _checked(deepcopy(resume), resume_pin, header, members)
    )
    _require(len(rows) < through, "No later complete epoch requested")
    n = stub.interrupt_after
    _require(
        n is None or (type(n) is int and 1 <= n <= (through - len(rows)) * _STEPS),
        "Invalid interruption position",
    )
    _check_view(view, members)
    prev = rows[-1] if rows else _initial(header)
    while len(rows) < through:
        current = _epoch(prev, members, stub)
        if current is None:
            raise Interrupted(stub.events[-1]["step"], *_seal(header, rows))
        rows.append(current)
        prev = current
    return _seal(header, rows)


def verify_for_selection(receipt, pin, *, run_id):
    """F09 只取 65 个已核对的符号状态，不提供训练视图、监督、模型或正式资格。"""
    header, members = _header(run_id)
    rows = _checked(deepcopy(receipt), pin, header, members)
    _require(len(rows) == _EPOCHS, "Selection requires 65 complete epochs")
    fields = ("epoch", "steps", "model", "buffers", "state_sha256")
    return [{k: row[k] for k in fields} for row in rows]
