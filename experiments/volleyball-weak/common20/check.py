"""八个验证视频各首段的限定核验。没有完整验证、训练或测试选项。"""

import argparse
from itertools import groupby
from pathlib import Path
import platform
import subprocess

import numpy as np
import yaml

import calibrate
import paired
from utils.experiment.volleyball_weak.archive import DATA, ROOT
from utils.experiment.volleyball_weak.native import read_clip, window, COMMON
from utils.experiment.volleyball_weak.roster import (
    reference,
    register,
    checked,
    REFERENCE,
)
from utils.io import bits, need, read, sha, save, now
from utils.readers.volleyball_batch import decode

HERE = Path(__file__).resolve().parent
PLAN = HERE / "protocol.yaml"
OUT = calibrate.RESULT / "verification.json"


def protocol():
    need(
        sha(PLAN) == "5ea78a9a67c5c113b85cd1c99a76c36089195690c4768df6b4075c6c606e0887",
        "Unexpected common 20-frame scope",
    )
    cfg = yaml.safe_load(PLAN.read_bytes())
    need(
        cfg["numpy"] == np.__version__
        and sha(calibrate.RESULT / "calibration.json") == cfg["calibration_sha256"],
        "Wrong calibration or NumPy",
    )
    return cfg


def sources():
    files = [
        Path(__file__).resolve(),
        HERE / "paired.py",
        PLAN,
        ROOT / "atsr/pipeline.py",
        ROOT / "atsr/resources/volleyball/atsr_1.0.0.yaml",
        ROOT / "utils/experiment/volleyball_weak/runner/repair.py",
        ROOT / "utils/experiment/nba/perturb.py",
        ROOT / "utils/experiment/sor_evidence.py",
        ROOT / "utils/readers/volleyball_batch.py",
        ROOT / "utils/readers/anatomy.py",
        *(ROOT / "utils/experiment/inputs").glob("*.py"),
        *(ROOT / "atsr/sor").glob("*.py"),
        *(ROOT / "atsr/ofmr").glob("*.py"),
    ]
    return {str(x.relative_to(ROOT)): sha(x) for x in files}


def first_per_video(groups):
    validation = groups["validation"]
    samples = [
        next(rows) for _, rows in groupby(validation, key=lambda k: k.split("-")[0])
    ]
    need(
        len(validation) == len(set(validation)) == 773
        and len(samples) == 8
        and len({k.split("-")[0] for k in samples}) == 8
        and not set(samples).intersection(groups["train"] + groups["test"]),
        "Wrong validation sample",
    )
    return samples


def aligned(sid, fs, members):
    video, anchor = sid.split("-")
    raw = read_clip(DATA, video, anchor, hashes=members)
    short = window(raw)
    full = decode(
        int(anchor),
        checked(REFERENCE, f"joints/{video}/{anchor}.pickle", fs),
        checked(REFERENCE, f"volleyball_ball_annotation/{video}/{anchor}.txt", fs),
    )
    need(
        np.array_equal(full["ball"], raw.ball)
        and np.array_equal(full["frames"], full["ball_frames"][COMMON])
        and np.array_equal(short.ball, raw.ball[10:30])
        and np.array_equal(short.pose, raw.pose[10:30]),
        "Unexpected window or ball",
    )
    return full["xy"], short


def verify():
    cfg = protocol()
    thresholds = {"V": calibrate.V, "R": calibrate.load()["threshold"]}
    groups, members = register(calibrate.INPUT / "import")
    ids, fs = first_per_video(groups), reference()
    summary = []
    for sid in ids:
        full, short = aligned(sid, fs, members)
        for name, xy, identity in (
            ("FS-20", full, None),
            ("WS-20", short.pose[..., :2], paired.identity(short.ids, short.ambiguous)),
        ):
            cuts = {key: thresholds[key] for key in cfg["arms"][name]}
            versions = []
            for condition, draw, raw, miss, off, scales in paired.inputs(
                xy, sid, name, cfg
            ):
                predictions = paired.predict(raw, cuts)
                # 预测端只见当前输入。每个方法的输出先记摘要，再与来源内的评价掩码连接。
                sealed = {
                    method: {
                        key: bits(state[key])
                        for key in (
                            "coordinates",
                            "post_valid",
                            "alarm",
                            "accepted",
                            "M_remain",
                        )
                    }
                    for method, state in predictions.items()
                }
                rows = [
                    paired.score(xy, miss, off, scales, state, identity)
                    for state in predictions.values()
                ]
                fields = (
                    "native",
                    "artificial",
                    "filled",
                    "evaluable",
                    "targets",
                    "background",
                )
                need(
                    len({tuple(row[k] for k in fields) for row in rows}) == 1,
                    "Unpaired denominators",
                )
                versions.append(
                    dict(
                        condition=condition,
                        draw=draw,
                        input_sha256=bits(raw),
                        missing=bits(miss),
                        offset=bits(off),
                        counts={k: rows[0][k] for k in fields},
                        sealed=sealed,
                    )
                )
            need(len(versions) == 22, "Incomplete condition set")
            summary.append(
                dict(
                    sample_id=sid,
                    source=name,
                    clean=bits(xy),
                    ball=bits(short.ball),
                    versions=versions,
                )
            )
    return dict(
        schema="atsr.ws20.engineering-check.v1",
        calibration_sha256=cfg["calibration_sha256"],
        thresholds=thresholds,
        samples=ids,
        split=cfg["split"],
        scope=cfg["scope"],
        sampling=cfg["sampling"],
        seeds=cfg["seeds"],
        generator=cfg["generator"],
        paired_sources=len(summary) // 2,
        aligned_clip_windows=len(summary),
        versions=sum(len(r["versions"]) for r in summary),
        sealed_paths=sum(len(v["sealed"]) for r in summary for v in r["versions"]),
        checks=[
            "ball_and_time",
            "within_source_common_input",
            "shared_alarms_per_threshold",
            "V_parity_frozen_20",
            "paired_denominators",
            "WS_ID_partition",
        ],
        python=platform.python_version(),
        numpy=np.__version__,
        test=False,
        model_training=False,
        labels_used=False,
        frozen=False,
        full_validation=False,
        records=summary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    check = parser.parse_args().verify
    need(
        OUT.resolve() == OUT and (check or not OUT.exists()),
        "Unsafe or existing receipt",
    )
    code = sources()
    data = verify()
    need(code == sources(), "Source changed during check")
    data["sources"] = code
    if check:
        old = read(OUT)
        old.pop("time")
        old.pop("git_head")
        need(old == data, "Paired check replay differs")
    else:
        save(
            OUT,
            dict(
                data,
                time=now(),
                git_head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
            ),
        )
    print({k: v for k, v in data.items() if k not in ("sources", "records")})
    print(sha(OUT))


if __name__ == "__main__":
    main()
