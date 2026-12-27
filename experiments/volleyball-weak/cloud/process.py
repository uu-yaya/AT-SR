"""WS-41 独立监控与回传清单。监控进程不导入实验模块。"""

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

RUN = Path("runs")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def snapshot():
    path = RUN / "train/epochs.json"
    epochs = read(path) if path.is_file() else []
    row = epochs[-1] if epochs else {}
    record = {
        "time": datetime.now(timezone(timedelta(hours=8))).isoformat(
            timespec="seconds"
        ),
        "free_GiB": round(shutil.disk_usage(".").free / 2**30, 2),
        "epoch": len(epochs),
        "updates": row.get("updates"),
        "validation_correct": row.get("correct"),
        "best_correct": max((x["correct"] for x in epochs), default=None),
        "trained": (RUN / "train/trained.json").is_file(),
        "predictions_sealed": (RUN / "predict/seal.json").is_file(),
    }
    try:
        record["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=8,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        record["gpu_error"] = type(error).__name__
    return record


def monitor(stage, commands):
    path = RUN / "monitor.jsonl"
    start = time.monotonic()
    with path.open("a", buffering=1) as stream:
        child = subprocess.Popen([sys.executable, "-Bu", *commands])
        while True:
            try:
                status = snapshot()
            except (ValueError, KeyError, OSError) as exc:
                status = {"monitor_error": str(exc)}
            status.update(
                stage=stage,
                pid=child.pid,
                seconds=round(time.monotonic() - start, 2),
                exit=child.poll(),
            )
            print(json.dumps(status), file=stream, flush=True)
            if status["exit"] is not None:
                return status["exit"]
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass


def assets(root):
    files = {}
    for f in sorted(root.rglob("*")):
        require(not f.is_symlink(), "Unexpected symlink")
        if not f.is_dir():
            require(
                f.is_file() and not f.name.endswith((".partial", ".tmp")),
                "Unfinished artifact",
            )
            files[f.relative_to(root).as_posix()] = digest(f)
    return files


def check_release(stage):
    release = read(Path("release.json"))
    for name in ("wheelhouse", "train", "predict"):
        if name != "predict" or stage == "predict":
            member = name + ".sha256"
            require(
                digest(Path("..") / member) == release["archives"][member],
                "Archive identity mismatch: " + name,
            )


def manifest(root, phase, core):
    require(phase in {"train", "predict"}, "Invalid phase")
    require(
        len(core) == 64 and all(x in "0123456789abcdef" for x in core), "Bad core id"
    )
    audit = read(root / (phase + "-audit.json"))
    require(
        audit["test_labels_opened"] is False and audit["training"]["epochs"] == 65,
        "Invalid audit",
    )
    require(
        audit["training"]["trained_sha256"] == digest(root / "train/trained.json"),
        "Training changed",
    )
    if phase == "predict":
        require(
            audit["predictions"]["seal_sha256"] == digest(root / "predict/seal.json"),
            "Prediction changed",
        )
    else:
        require(not (root / "predict").exists(), "Prediction already present")
    return dict(schema="ws41.return.v1", phase=phase, core=core, files=assets(root))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    sub.add_parser("inputs").add_argument("phase", choices=["train", "predict"])
    m = sub.add_parser("monitor")
    m.add_argument("stage", choices=["train", "resume", "predict"])
    m.add_argument("commands", nargs=argparse.REMAINDER)
    for action in ("seal", "check"):
        a = sub.add_parser(action)
        a.add_argument("phase", choices=["train", "predict"])
        a.add_argument("core")
        a.add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.action == "status":
        print(json.dumps(snapshot()))
    elif args.action == "monitor":
        raise SystemExit(monitor(args.stage, args.commands))
    elif args.action == "inputs":
        check_release(args.phase)
    else:
        root = args.folder
        file = root / (args.phase + "-return.json")
        current = manifest(root / "runs", args.phase, args.core)
        if args.action == "seal" and not file.exists():
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, sort_keys=True, indent=2) + "\n")
            tmp.rename(file)
        require(read(file) == current, "Return files differ")
        print(digest(file))


if __name__ == "__main__":
    main()
