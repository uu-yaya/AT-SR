"""V06。沿用作者余弦倍率，验证频率由当前协议独立决定。"""

import math
from copy import deepcopy
import torch
from mpgcn import scheduler

from utils.io import need
from utils.readers.volleyball_inventory import EXPECTED
from ..mpgcn_verify import config, version


def plan():
    cfg = config()
    schedule = cfg["scheduler_args"][cfg["lr_scheduler"]]
    data = cfg["dataset_args"]
    steps, rem = divmod(EXPECTED["train"][1], data["train_batch_size"])
    need(rem == 0, "Nonintegral training batches")
    size = data["eval_batch_size"]
    lengths = [
        min(size, EXPECTED["validation"][1] - i)
        for i in range(0, EXPECTED["validation"][1], size)
    ]
    return dict(
        steps=steps,
        epochs=schedule["max_epoch"],
        warmup=schedule["warm_up"] * steps,
        total=steps * schedule["max_epoch"],
        base=cfg["optimizer_args"][cfg["optimizer"]]["lr"],
        validation=lengths,
    )


def optimizer_for(parameters):
    cfg = config()
    need(
        cfg["optimizer"] == "SGD" and cfg["lr_scheduler"] == "cosine",
        "Wrong optimizer or scheduler",
    )
    opt = torch.optim.SGD(parameters, **cfg["optimizer_args"]["SGD"])
    # 作者同时返回了历史验证间隔函数，此处只取倍率。
    _, multiplier = scheduler.create(
        "cosine", plan()["steps"], **cfg["scheduler_args"]["cosine"]
    ).get_lambda()
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def audit(trace, validation):
    """独立使用 math.cos 和步数公式复算。最后一行只核终态。"""
    p = plan()
    n, w, base = p["total"], p["warmup"], p["base"]
    need(len(trace) == n + 1, f"Expected {n + 1} positions, got {len(trace)}")
    errors = []
    for s, row in enumerate(trace):
        expected = (
            base * s / w
            if s < w
            else (base / 2) * (1 + math.cos(math.pi * (s - w) / (n - w)))
        )
        need(
            row["step"] == s and row["last_epoch"] == s and row["updates"] == (s < n),
            f"Schedule position {s}: wrong update order",
        )
        for k in ("lr", "scheduler_lr"):
            error = abs(row[k] - expected)
            need(
                error <= 1e-15 and (expected != 0 or row[k] == 0),
                f"Step {s} {k}: expected {expected}, got {row[k]}",
            )
            errors.append(error)
    need(len(validation) == p["epochs"], "Every epoch needs validation")
    for epoch, v in enumerate(validation, 1):
        end = epoch * p["steps"]
        need(
            v["epoch"] == epoch
            and v["before"] == v["after"] == end
            and v["sizes"] == p["validation"]
            and v["unchanged"] is True,
            f"Invalid validation boundary at epoch {epoch}",
        )
    return max(errors)


def verify(*, out=None):
    p = plan()
    # 独立标量只承载优化器状态。无梯度、无模型，不执行训练。
    carrier = torch.nn.Parameter(torch.zeros(()))
    opt, clock = optimizer_for([carrier])
    trace = []
    checks = []

    def position(s):
        return dict(
            step=s,
            lr=float(opt.param_groups[0]["lr"]),
            scheduler_lr=float(clock.get_last_lr()[0]),
            last_epoch=clock.last_epoch,
            updates=s < p["total"],
        )

    batch_size = config()["dataset_args"]["eval_batch_size"]
    for e in range(p["epochs"]):
        for b in range(p["steps"]):
            trace.append(position(e * p["steps"] + b))
            opt.step()
            clock.step()
        before = clock.last_epoch
        state = deepcopy((opt.state_dict(), clock.state_dict()))
        sizes = [
            min(batch_size, EXPECTED["validation"][1] - start)
            for start in range(0, EXPECTED["validation"][1], batch_size)
        ]
        checks.append(
            dict(
                epoch=e + 1,
                before=before,
                after=clock.last_epoch,
                sizes=sizes,
                unchanged=state == (opt.state_dict(), clock.state_dict()),
            )
        )
    trace.append(position(p["total"]))
    error = audit(trace, checks)
    need(
        not opt.state and carrier.grad is None and carrier.item() == 0,
        "Unexpected parameter update",
    )
    return dict(
        version=version(
            "utils/experiment/predict/mpgcn_schedule.py",
            "utils/readers/volleyball_inventory.py",
            "models/mpgcn/scheduler/__init__.py",
            "models/mpgcn/scheduler/lr_schedulers.py",
        ),
        schedule=p,
        trace=trace,
        validation=checks,
        max_abs=error,
        tolerance=1e-15,
        model_steps=0,
        actual_validation=False,
    )
