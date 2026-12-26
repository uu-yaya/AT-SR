"""每次调用只载入一个已登记档位，在新进程中执行一个 Formal 阶段。"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import numpy as np

from utils.io import need, read, sha
from .pad_contract import checked_json, checked_bytes

HERE = Path(__file__).resolve().parents[2] / "experiments/alarm_grid"
PLAN = read(HERE / "plan.json")
BASE_CAL = "65d90e6b3bfb59e5b996f263ca722422160d5ab8a3a06d9960a9a663ebcb937b"
P5 = "94b157a2b6f2e47dfed8ed5b824e234994380c7f40dc5603501b80e570ac948d"
WORK = HERE / "workdir"


def publish(path, doc):
    data = (
        json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        need(path.read_bytes() == data, f"Conflicting publication {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return sha256(data).hexdigest()


def register(x):
    import platform
    from io import BytesIO
    from .formal_pairs_generate import REGISTRATION_PIN, PROTOCOL_PIN
    from .formal_pad import PAIRS

    reg = checked_json(x / "registration.json", REGISTRATION_PIN)
    protocol = checked_json(x / "protocol.json", PROTOCOL_PIN)
    audit = checked_json(x / "p5-audit.json", P5)
    need(
        protocol["seeds"] == PLAN["fixed"]["protocol_seeds"]
        and protocol["version"] == PLAN["reference"]
        and reg["bootstrap"]["seed"] == PLAN["fixed"]["bootstrap_video_seed"]
        and audit["epoch"] == 41
        and reg["data"]["B2"] == "P99.9",
        "Formal identity",
    )
    for split, h in PAIRS.items():
        checked_json(x / "pairs/pins" / (split + ".json"), h)
    cal = checked_json(x / "pad/calibration.json", BASE_CAL)
    scores = []
    for i, pin in enumerate(cal["batches"]):
        with np.load(
            BytesIO(checked_bytes(x / f"pad/fit/{i:04d}.npz", pin)), allow_pickle=False
        ) as b:
            scores.append(np.where(b["peak"], b["score"], 0.0)[b["can"]])
    a = np.concatenate(scores)
    need(
        a.size == 8820144 and np.isfinite(a).all() and len(scores) == 85,
        "Bad C0 training record",
    )
    bp = PLAN["levels_bp"]
    need(sorted(PLAN["order_bp"]) == bp == sorted(set(bp)), "Duplicate levels")
    thresholds = np.quantile(a, 1 - np.array(bp) / 10000, method="linear")
    need(
        (np.diff(thresholds) < 0).all()
        and thresholds[bp.index(50)] == 1.330834063894972,
        "Calibration",
    )
    levels = {
        str(k): {"tau": float(t), "alpha": k / 10000, "alarms": int((a > t).sum())}
        for k, t in zip(bp, thresholds, strict=True)
    }
    doc = dict(
        plan=sha(HERE / "plan.json"),
        calibration=BASE_CAL,
        levels=levels,
        training_count=int(a.size),
        registration=REGISTRATION_PIN,
        protocol=PROTOCOL_PIN,
        pairs=PAIRS,
        p5=P5,
        model=audit["model_sha256"],
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
    )
    print("registered", publish(WORK / "registration.json", doc), levels, flush=True)


def setup(tau, alpha):
    from atsr import pipeline, pad
    from atsr.pad import (
        missing_state_parser as params,
        temporal_offset_detector as temporal,
    )
    from atsr.sor import (
        independent_temporal_reference_construction as itrc,
        neighbour_candidates as nb,
    )
    from . import pad_contract as contract, formal_pad as pred

    # 先验原配置及摘要。仅在本档进程内替换 PAD-G 参数，资源文件保持原样。
    cfg = pipeline._config()
    baseline = params.get_parameters
    need(
        cfg["detector"]["threshold"] == baseline().threshold == 1.330834063894972
        and cfg["gate"]["threshold"] == 0.18359375
        and cfg["offset"]["max_span"] == 6,
        "Frozen configuration",
    )
    active = replace(baseline(), threshold=tau, target_percent=alpha * 100)

    def parameters(profile="PAD-G"):
        return active if profile == "PAD-G" else baseline(profile)

    for module in (params, temporal, pad, pipeline, contract):
        module.get_parameters = parameters
    cfg["detector"]["threshold"] = pred.G = itrc.G_THRESHOLD = nb.G_THRESHOLD = tau
    need(
        temporal.get_parameters().threshold
        == pipeline._config()["detector"]["threshold"]
        == tau,
        "Inactive tau",
    )


def scope(k):
    doc = read(WORK / "registration.json")
    need(
        doc["plan"] == sha(HERE / "plan.json") and k in PLAN["levels_bp"],
        "Unknown arm or changed design",
    )
    arm = doc["levels"][str(k)]
    need(arm["alpha"] == k / 10000, "Wrong calibration")
    out = WORK / f"bp{k:03d}"
    return out, arm["alpha"], arm["tau"]


def execute(stage, x, k):
    from . import formal_pad as pred

    out, alpha, tau = scope(k)
    setup(tau, alpha)
    if stage == "fit":
        from . import grid_pad

        if not (out / "pad/calibration-pin.json").exists():
            out.mkdir(exist_ok=True)
            need(grid_pad.fit(x, out, alpha) == tau, "Independent calibration differs")
    pin = read(out / "pad/calibration-pin.json")["sha256"]
    doc = checked_json(out / "pad/calibration.json", pin)
    need(
        doc["thresholds"][2]["threshold"] == tau
        and doc["thresholds"][2]["alpha"] == alpha
        and doc["C0"]["alarm"]
        == read(WORK / "registration.json")["levels"][str(k)]["alarms"],
        "Wrong train fit",
    )
    pred.CAL = pin
    if stage == "fit":
        print(k, "fit verified", tau)
    elif stage == "validation":
        from . import grid_validation

        result = grid_validation.run(x, out, tau)
        print(k, "validation", result["methods"]["AT-SR"], flush=True)
    else:
        from . import grid_test

        grid_test.run(x, out, tau, stage)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "register":
        register(Path(sys.argv[2]).resolve())
    else:
        execute(step, Path(sys.argv[2]).resolve(), int(sys.argv[3]))
