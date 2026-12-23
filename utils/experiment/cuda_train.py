"""python -m utils.experiment.cuda_train {synthetic,train,review} --help。"""

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from filelock import FileLock

from utils.io import need, now, save, sha
from . import cuda_train_core as core
from .inputs.build import fingerprint
from .mpgcn_fixed_validation import digest
from .pad_contract import checked_json
from .predict import mpgcn_direct as direct

WARM, TIMED, VALID = 2, 10, 5
SCHEMA = "atsr.mpgcn.synthetic.cuda.v1"


def report(**fields):
    print(json.dumps(dict(time=now(), **fields), allow_nan=False), flush=True)


def elapsed(start):
    torch.cuda.synchronize()
    return perf_counter() - start


def fixture():
    samples = []
    for i in range(16):
        window = direct.fixture()
        window["xy"][10, 7, 10, 0] += 137 * i
        samples.append(direct.mpgcn_direct.streams(**window))
    return torch.from_numpy(np.stack(samples)), torch.arange(16) % 8


def rejected(call):
    try:
        call()
    except ValueError as exc:
        return str(exc)
    raise ValueError("Unnoticed synthetic fault")


def continuation(engine, x, y, step, identity):
    order, batches = core.batches(len(x), engine.sampler, engine.loader)
    batch = next(iter(batches))
    need(batch.tolist() == order, "Loader diverged from sampler")
    event = engine.update(x[batch], y[batch], step)
    validation = core.blind(engine.net, [str(i) for i in range(5)], x[:5])
    return dict(
        order=order,
        event=event,
        tail=validation,
        state=core.state_summary(engine.snapshot(identity)),
    )


def check_gate(gate, cfg):
    need(
        gate["schema"] == SCHEMA
        and gate["ok"] is True
        and gate["synthetic"] is True
        and gate["formal_eligible"] is False
        and gate["runtime"] == cfg
        and gate["shape"] == [16, *core.SHAPE]
        and gate["exact_resume"] is True
        and gate["parameter_changes"] == [False, True]
        and gate["complete_updates"] == WARM + TIMED
        and len(gate["timed"]) == TIMED
        and gate["warmups"] == WARM
        and set(gate["blocked"]) == {"pin", "identity", "rng", "step", "momentum"}
        and all(gate["blocked"].values()),
        "Invalid synthetic CUDA acceptance",
    )
    peak = gate["memory"]
    need(
        0 < peak["peak_allocated"] <= peak["peak_reserved"] < peak["total"]
        and peak["free"] > 0
        and gate["before"]["free"] > peak["peak_reserved"],
        "No measured GPU headroom",
    )
    for field in (
        "train_step_seconds",
        "validation_batch_seconds",
        "estimated_compute_seconds",
    ):
        need(0 < gate[field] and math.isfinite(gate[field]), "Invalid synthetic timing")


def synthetic(out, cfg):
    """合成验收只保留核验数据。正式进程不读取此处的临时检查点。"""
    identity = fingerprint(dict(schema=SCHEMA, runtime=cfg, run=uuid4().hex))
    x, y = fixture()
    torch.cuda.reset_peak_memory_stats()
    before = core.memory()
    engine = core.Engine()
    initial = digest(dict(engine.net.named_parameters()))
    changed, warmup = [], []
    for step in range(WARM):
        warmup.append(engine.update(x, y, step))
        changed.append(initial != digest(dict(engine.net.named_parameters())))
        engine.snapshot(identity)
        report(stage="warmup", update=step + 1, memory=core.memory())
    torch.cuda.synchronize()
    start = perf_counter()
    timed = [engine.update(x, y, step) for step in range(WARM, WARM + TIMED)]
    train_seconds = elapsed(start) / TIMED
    checkpoint = engine.snapshot(identity)
    summary = core.state_summary(checkpoint)
    keys = [str(i) for i in range(16)]
    reference = core.blind(engine.net, keys, x)
    start = perf_counter()
    for _ in range(VALID):
        need(reference == core.blind(engine.net, keys, x), "Non-repeatable validation")
    val_seconds = elapsed(start) / VALID
    need(
        core.state_summary(engine.snapshot(identity)) == summary,
        "Validation mutated state",
    )
    path = out / "synthetic-only.pt"
    pin = core.save_state(path, checkpoint)
    step = WARM + TIMED
    uninterrupted = continuation(engine, x, y, step, identity)
    del engine
    restored = core.Engine()
    state = core.load_state(path, pin)

    def load():
        restored.restore(state, identity, step, summary)

    blocked = dict(
        pin=rejected(lambda: core.load_state(path, "0" * 64)),
        identity=rejected(lambda: restored.restore(state, "foreign", step, summary)),
        step=rejected(lambda: restored.restore(state, identity, step + 1, summary)),
    )
    state["rng"]["cuda"][0] ^= 1
    blocked["rng"] = rejected(load)
    state["rng"]["cuda"][0] ^= 1
    buffer = next(iter(state["optimizer"]["state"].values()))["momentum_buffer"]
    buffer.flatten()[0] += 1
    blocked["momentum"] = rejected(load)
    state = core.load_state(path, pin)
    load()
    need(reference == core.blind(restored.net, keys, x), "Reloaded predictions differ")
    replay = continuation(restored, x, y, step, identity)
    need(digest(uninterrupted) == digest(replay), "Continuation changed after reload")
    path.unlink()
    gate = dict(
        schema=SCHEMA,
        ok=True,
        synthetic=True,
        formal_eligible=False,
        runtime=cfg,
        identity=identity,
        time=now(),
        shape=list(x.shape),
        initial_parameters=initial,
        warmups=WARM,
        warmup_events=warmup,
        parameter_changes=changed,
        timed=timed,
        complete_updates=step,
        replayed_next_update=step + 1,
        blocked=blocked,
        exact_resume=True,
        checkpoint=summary,
        continuation=uninterrupted,
        before=before,
        memory=core.memory(),
        train_step_seconds=train_seconds,
        validation_batch_seconds=val_seconds,
        validation_batches_timed=VALID,
        estimated_compute_seconds=11050 * train_seconds + 65 * 49 * val_seconds,
    )
    check_gate(gate, cfg)
    target = out / "gate.json"
    save(target, gate)
    report(
        stage="synthetic_passed",
        gate=str(target),
        gate_sha256=sha(target),
        memory=gate["memory"],
        estimated_compute_seconds=gate["estimated_compute_seconds"],
    )


def parse():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("synthetic", "train", "review"):
        p = sub.add_parser(mode, allow_abbrev=False)
        p.add_argument("--out", type=Path, required=True, help="Private run directory")
        if mode != "synthetic":
            p.add_argument("--gate", type=Path, required=True)
            p.add_argument("--gate-sha256", required=True)
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--manifest-sha256", required=True)
            p.add_argument(
                "--resume-sha256",
                required=mode == "review",
                help="Pinned latest current.json",
            )
    return parser.parse_args()


def stop(signum, frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    os.umask(0o077)
    args = parse()
    out = args.out = args.out.resolve()
    if not getattr(args, "resume_sha256", None):
        out.mkdir(parents=True, exist_ok=False)
    need(out.is_dir(), "Missing run directory")
    with FileLock(out / "running.lock", timeout=0):
        signal.signal(signal.SIGTERM, stop)
        attempt = uuid4().hex
        header = dict(attempt=attempt, mode=args.mode, time=now(), command=sys.argv)
        save(out / f"start-{attempt}.json", header)
        try:
            cfg = core.settings()
            import torchvision
            cfg["torchvision"] = str(torchvision.__version__)
            cfg["wheel_metadata"] = [version("torch"), version("torchvision")]
            need(cfg["wheel_metadata"] == ["2.11.0", "0.26.0"], "Metadata mismatch")
            need(
                cfg["torch"] == "2.11.0+cu130" and cfg["torchvision"] == "0.26.0+cu130",
                "CUDA wheel mismatch",
            )
            report(
                stage="runtime",
                device=cfg["device"],
                memory=core.memory(),
                attempt=attempt,
            )
            if args.mode == "synthetic":
                synthetic(out, cfg)
            else:
                gate = checked_json(args.gate.absolute(), args.gate_sha256)
                check_gate(gate, cfg)
                need(
                    core.memory()["free"] > gate["memory"]["peak_reserved"],
                    "Insufficient GPU headroom",
                )
                from .cuda_train_formal import execute

                execute(args, cfg, attempt, report)
        except BaseException as exc:
            failure = out / f"failure-{attempt}.json"
            failed = dict(
                **header, failed=now(), error=f"{type(exc).__name__}: {exc}", ok=False
            )
            if torch.cuda.is_initialized():
                try:
                    failed["memory"] = core.memory()
                except RuntimeError:
                    pass
            save(failure, failed)
            report(stage="failed", failure=str(failure), reason=failed["error"])
            raise


if __name__ == "__main__":
    main()
