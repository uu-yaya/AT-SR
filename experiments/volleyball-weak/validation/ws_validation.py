"""固定 WS-41 验证批次的候选、划分、输入顺序与回执。"""

import argparse
from pathlib import Path
import re
import yaml
import numpy as np
from utils.io import read, need, sha, verify_files
from utils.experiment.volleyball_weak.archive import ROOT, EXPERIMENT
from utils.readers.anatomy import COCO
from ws_trace import plan, sources

HERE = Path(__file__).resolve().parent
POLICY = EXPERIMENT / "results/ws-sampling-20261226/policy.json"
CAL = EXPERIMENT / "results/ws-pad-20261226"
CONFIG = HERE / "protocol.yaml"
SAMPLING = ("ws_p999", "position_uniform", "fs_p999")
VERSIONS = [("clean", "C0", 0)] + [
    (s, c, d) for s in SAMPLING for d in (1, 2, 3) for c in ("C3", "C4")
]


def paths():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    run = p.parse_args().run
    need(re.fullmatch(r"ws-validation-[a-zA-Z0-9_-]+", run), "Invalid validation run")
    work, out = (EXPERIMENT / k / run for k in ("workdir", "results"))
    need(work == work.resolve() and out == out.resolve(), "Unexpected alias")
    return work, out


def protocol():
    need(
        sha(CONFIG)
        == "04dee10be614fc848e828666ffa1a141cdcb1302318bb4cf18d61a455d156a4a",
        "Wrong plan",
    )
    cfg = yaml.safe_load(CONFIG.read_bytes())
    need(
        np.__version__ == cfg["numpy"]
        and sha(POLICY) == cfg["sampling_sha256"]
        and sha(CAL / "receipt.json") == cfg["calibration_receipt_sha256"],
        "Changed training proof",
    )
    receipt = read(CAL / "receipt.json")
    verify_files(CAL, receipt["outputs"])
    seal = EXPERIMENT / "workdir/ws-pad-20261226/trace.json"
    need(
        sha(seal) == receipt["trace_sha256"]
        and read(seal)["source_sha256"] == sources(),
        "PAD source differs from training",
    )
    a = read(CAL / "candidates.json")
    policy = read(POLICY)
    need(
        a["training_only"]
        and a["chosen_policy"] is None
        and a["chosen_rate"] is None
        and a["coco_order"] == list(COCO) == policy["joints"]
        and policy["target"] == "WS-41",
        "Wrong axes, scope or thresholds",
    )
    arms = [dict(method="FS-G", alpha=None, threshold=a["fs_transfer"]["threshold"])]
    for method, field in (("G", "global_thresholds"), ("J", "joint_thresholds")):
        for k in plan()[method]:
            cut = a[field][str(k)]
            need(
                np.shape(cut) == ((17,) if method == "J" else ())
                and np.isfinite(cut).all(),
                "Wrong threshold shape",
            )
            arms.append(dict(method=method, alpha=k / 1000, threshold=cut))
    return dict(
        **cfg,
        versions=list(map(list, VERSIONS)),
        arms=arms,
        design_sha256=sha(CONFIG),
        shared_sha256=sha(__file__),
    )


def verify_protocol(work):
    actual = read(work / "protocol.json")
    need(actual == protocol(), "Changed validation protocol")
    return actual
