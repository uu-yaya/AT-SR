"""按档执行已冻结的 Formal，逐阶段独立校验。测试只读取已经封存的选档决定。"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

from utils.io import need, read, sha, now
from .grid_entry import scope, setup, publish, P5
from .grid_select import locked

EXPORTER = "f3cb9a8025f078fd887a0127e0edddb099ce8fe55779862a231526755069c592"
STAGES = {
    "pad": [
        "pad/grid-review.json",
        "pad/test-seal.json",
        "pad/evaluation/test/D1/report.json",
        "pad/evaluation/test/D23/report.json",
        "pad/evaluation/test/D4/report.json",
    ],
    "local": [
        "analysis-freeze.json",
        "sor/reports/test/tables.json",
        "recover/tables/report.json",
        "recover/joins/receipt.json",
        "recover/score/index.json",
        "recover/ready.json",
    ],
    "features": ["network-input/index.json"],
    "observe": ["network-proof.json"],
    "metrics": ["local-metrics/index.json", "local-metrics/receipt.json"],
    "infer": ["network-output/final.json", "network-output/validation.json"],
    "scores": [
        "recognition/tables.json",
        "recognition/binding.json",
        "recognition/links.json",
    ],
    "timing": ["timing.json", "汇总/清单.json"],
}


def _mount(x, out):
    need(
        x != out and out.resolve() == out and out == scope(int(out.name[2:]))[0],
        "Bad run location",
    )
    for name in (
        "registration.json",
        "protocol.json",
        "score_export.py",
        "p5-audit.json",
    ):
        if not (out / name).exists():
            shutil.copyfile(x / name, out / name)
        need(sha(out / name) == sha(x / name), name)
    need(
        sha(out / "score_export.py") == EXPORTER and sha(out / "p5-audit.json") == P5,
        "Formal dependency mismatch",
    )
    # APFS 写时复制，所有输入固定。绝不向原始目录写入。
    for name in ("pairs", "train-input", "t4"):
        if not (out / name).exists():
            subprocess.run(
                ["/bin/cp", "-cR", str(x / name), str(out / name)], check=True
            )
        need((out / name).resolve() == out / name, "Unexpected shared link")


def _parent(out, stage, lock):
    tau = scope(int(out.name[2:]))[2]
    chain = lock
    for s, files in STAGES.items():
        if s == stage:
            break
        path = out / "stages" / (s + ".json")
        d = read(path)
        need(
            d["parent"] == chain
            and d["stage"] == s
            and d["tau"] == tau
            and d["lock"] == lock
            and d["files"] == {p: sha(out / p) for p in files},
            "Stale " + s,
        )
        chain = sha(path)
    return chain


def _bind(out, tau, stage):
    from . import grid_local, formal_local_source as src, formal_observed as obs

    src.FREEZE = grid_local.bind(out, tau)
    src.REPORT = sha(out / "recover/tables/report.json")
    src.SCORE = sha(out / "recover/score/index.json")
    src.D4_LINK = sha(out / "recover/joins/receipt.json")
    if stage != "features":
        obs.ANCHOR = src.PIN = sha(out / "network-input/index.json")
        src.binding(out)
    if stage not in ("features", "observe", "metrics"):
        from . import formal_network

        formal_network.PROOF = sha(out / "network-proof.json")


def _worker(out, tau, stage):
    # macOS spawn 需要在子进程重新装入本档配置和依赖身份。
    from . import formal_pad

    _, a, t = scope(int(out.name[2:]))
    need(t == tau, "Worker threshold")
    setup(tau, a)
    formal_pad.CAL = read(out / "pad/calibration-pin.json")["sha256"]
    _bind(out, tau, stage)


def _cli(mod, *args):
    with patch.object(sys, "argv", [mod.__file__, *map(str, args)]):
        mod.main()


def _recognize(out, stage):
    from . import formal_network as nw

    final = out / "network-output/final.json"
    if stage == "infer":
        log = final.with_name("checkpoint.json")
        resume = sha(final) if final.exists() else sha(log) if log.exists() else None
        nw.run(out, P5, resume)
        nw.run(out, P5, sha(final))
        r = read(final)
        need(
            (len(r["pins"]), r["members"], r["physical_batches"]) == (99, 132363, 8316),
            "Short inference",
        )
    elif stage == "scores":
        from . import formal_results as score, formal_join as join

        _cli(score, out, sha(final))
        join.link(
            out,
            sha(out / "recognition/tables.json"),
            sha(out / "local-metrics/receipt.json"),
        )
    elif stage == "timing":
        from . import formal_timing as tm

        if not (out / "timing.json").exists():
            tm.run(out, sha(final))
        need(sha(out / "score_export.py") == EXPORTER, "Exporter changed")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(out / "score_export.py"),
                sha(out / "recognition/links.json"),
                sha(out / "timing.json"),
            ],
            check=True,
        )


def run(x, out, tau, stage):
    os.umask(0o077)
    lock = locked(out)
    need(stage in STAGES, "Unknown test stage")
    pin = _parent(out, stage, lock)
    path = out / "stages" / (stage + ".json")
    if path.exists():
        receipt = read(path)
        need(
            receipt["parent"] == pin
            and receipt["stage"] == stage
            and receipt["lock"] == lock
            and receipt["tau"] == tau
            and receipt["files"] == {p: sha(out / p) for p in STAGES[stage]},
            "Stage output changed",
        )
        return
    print(now(), out.name, stage, "started", flush=True)
    if stage == "pad":
        from . import grid_pad

        _mount(x, out)
        # 未封存的中断产物只在本档隔离。已封存的预测仍按原接口校验。
        import tempfile

        pad_dir = out / "pad"
        leftover = [
            pad_dir / "evaluation",
            pad_dir / "test-seal.json",
            pad_dir / "grid-review.json",
        ]
        for split in ("validation", "test"):
            for version in (pad_dir / split).glob("*"):
                pinpath = pad_dir / "pins" / split / (version.name + ".json")
                if version.is_dir() and not pinpath.exists():
                    leftover.append(version)
        for obj in leftover:
            if obj.exists():
                need(obj.resolve() == obj, "Unexpected leftover")
                quarantine = tempfile.mkdtemp(prefix="interrupted-", dir=out)
                obj.rename(os.path.join(quarantine, obj.name))
        grid_pad.run(x, out, scope(int(out.name[2:]))[1])
    elif stage == "local":
        from . import grid_local

        grid_local.run(x, out, tau)
    else:
        _bind(out, tau, stage)
        spawn = partial(
            ProcessPoolExecutor, initializer=_worker, initargs=(out, tau, stage)
        )
        if stage == "features":
            from . import formal_features as f

            with patch("concurrent.futures.ProcessPoolExecutor", spawn):
                _cli(f, out, "--workers", 3)
        elif stage == "observe":
            from . import formal_observed as obs

            with patch.object(obs, "ProcessPoolExecutor", spawn):
                _cli(obs, out)
        elif stage == "metrics":
            from . import formal_local_runner as local, formal_local_rollup as roll

            folder = out / "local-metrics"
            folder.mkdir(exist_ok=True)
            with patch.object(local, "ProcessPoolExecutor", spawn):
                _cli(local, "--root", folder, "--workers", 2)
            roll.aggregate(folder, sha(folder / "index.json"))
        else:
            _recognize(out, stage)
    receipt = dict(
        stage=stage,
        parent=pin,
        tau=tau,
        lock=lock,
        code=sha(__file__),
        time=now(),
        files={p: sha(out / p) for p in STAGES[stage]},
    )
    print(now(), out.name, stage, "complete", publish(path, receipt), flush=True)
