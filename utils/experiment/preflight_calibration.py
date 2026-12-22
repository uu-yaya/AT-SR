"""F04 只读复验与受控端合成标定。训练人体、完整回执、分用途参数分别交付。"""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from atsr.pad import get_parameters
from utils.io import need
from utils.readers.anatomy import COCO
from utils.readers.pad_training import calibration_profile
from . import preflight_sources as sources
from . import preflight_source_volleyball as vb
from .preflight import digest
from .predict import calibration, pad_components as comp, pad_trace

_GLOBAL = tuple(f"G/{i}" for i in range(1, 6))
_JOINT = tuple("J/" + name for name in COCO)
_MAIN = _GLOBAL[2]
_USAGE = {
    "1.1": (_MAIN,),
    "1.2": (_MAIN, *comp.ABLATIONS),
    "1.2-fixed": (_MAIN,),
    "1.3A": _GLOBAL,
    "1.3B": (_MAIN, *_JOINT),
    "1.4": (_MAIN,),
    "grouping": comp.GROUPS,
}


def _compute(rows, profile):
    """原轨迹只计算一次。不同方案共用 can，筛峰和标定样本按方案单独计算。"""
    shape = (len(rows), 16, 12, len(COCO))
    can = np.empty(shape, dtype=bool)
    peak = np.empty_like(can)
    score = np.empty(shape, dtype=np.float64)
    variants = {
        name: (np.empty_like(score), np.empty_like(can)) for name in comp.ABLATIONS
    }
    samples = {name: [] for name in comp.GROUPS}
    exclusions = {name: Counter() for name in comp.GROUPS}
    for i, row in enumerate(rows):
        trace = pad_trace.trace(
            row["xy"], observed=row["observed"], occupied=row["occupied"]
        )
        score[i], can[i], peak[i] = trace["score"], trace["can"], trace["peak"]
        for name, (values, selected) in variants.items():
            part = comp.variant(trace, name)
            values[i] = part["scores"][1:-1]
            selected[i] = part["selected"]
        for name in samples:
            values, reasons = comp.group_samples(trace, name, profile["joints"])
            samples[name].append(values)
            exclusions[name].update(reasons)
    common, joints = calibration.thresholds(
        *(a.reshape(-1, len(COCO)) for a in (score, can, peak)), profile
    )
    unit = profile["unit"]
    thresholds = [
        dict(key=k, role=role, unit=unit, **item)
        for keys, role, items in (
            (_GLOBAL, "global", common),
            (_JOINT, "joint", joints),
        )
        for k, item in zip(keys, items, strict=True)
    ]
    for name, (values, selected) in variants.items():
        stats = calibration.calibrate(
            values,
            can,
            selected,
            profile["joint_alpha"],
            filtered=name != "PeakFilter",
            witness=True,
        )
        thresholds.append(
            dict(
                key=name,
                role="ablation",
                unit="pixel" if name == "ScaleNorm" else unit,
                **stats,
            )
        )
    groups = []
    for name, parts in samples.items():
        stats = comp.boundary(name, np.stack(parts))
        need(
            sum(exclusions[name].values()) == stats["excluded"],
            "Unexpected grouping exclusions",
        )
        groups.append(
            dict(
                key=name,
                role="grouping",
                unit="pixel",
                reasons=dict(exclusions[name]),
                **stats,
            )
        )
    need(
        all(r["included"] > 0 and np.isfinite(r["threshold"]) for r in thresholds),
        "Missing eligible calibration centres",
    )
    return dict(thresholds=thresholds, boundaries=groups)


# 对 F02 独立固定的训练人体视图与本夹具 27 个结果的索引留证，不接受调用方覆盖。
_TRAIN = "1a976fc11b9b6475d44b36a32e8976154a1dbc4f121466701f46319048c0f724"
_INDEX = "889cbcbf11939b20abeef19ec73b228d9cd92cc6d5b404d1b7116fdea2054dbc"
_KEYS = {"thresholds": (*_GLOBAL, *_JOINT, *comp.ABLATIONS), "boundaries": comp.GROUPS}


def _contract():
    profile = calibration_profile("volleyball_hrnet")
    frozen = get_parameters("PAD-G")
    need(
        frozen.target_percent == 0.5
        and frozen.threshold == 1.330834063894972
        and profile["joint_alpha"] == profile["global_alpha"][2] == 0.005,
        "Frozen PAD-G target or threshold changed",
    )
    root = Path(__file__).resolve().parents[2]
    files = (
        "uv.lock",
        "utils/experiment/preflight_calibration.py",
        "utils/experiment/preflight_sources.py",
        "utils/experiment/preflight_source_volleyball.py",
        "utils/experiment/predict/calibration.py",
        "utils/experiment/predict/pad_components.py",
        "utils/experiment/predict/pad_trace.py",
        "utils/readers/anatomy.py",
        "atsr/pad/missing_state_parser.py",
        "atsr/pad/temporal_offset_detector.py",
        "atsr/pad/gap_endpoint_indexer.py",
        "atsr/resources/volleyball/parameters.json",
    )
    return dict(
        schema="atsr.pad.synthetic.calibration.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        split="train",
        condition="C0",
        role="calibrate",
        training_binding=_TRAIN,
        training_pose_sha256=vb.PINS["train", "pose"],
        members=2720,
        precision="float64",
        numpy=np.__version__,
        implementation={k: sha256((root / k).read_bytes()).hexdigest() for k in files},
        protocol=dict(
            version=profile["version"],
            sha256=profile["sha256"],
            target=profile["joint_alpha"],
            frozen_threshold=frozen.threshold,
            detector=frozen.version,
            quantile="linear",
            boundary="median",
        ),
    )


def seal_calibration(view):
    """仅由封存侧在 F02 单一训练人体视图上计算。另行保存返回的索引摘要。"""
    ticket = sources.verify_view(view, "calibrate", "train")
    need(ticket["binding"] == _TRAIN, "Different training source")
    contract = _contract()
    result = _compute(view["rows"], calibration_profile("volleyball_hrnet"))
    index = {r["key"]: digest(r) for rows in result.values() for r in rows}
    need(digest(index) == _INDEX, "Unexpected synthetic calibration results")
    header = dict(contract=contract, index=index)
    receipt = dict(**header, **result)
    pin = digest(header)
    verify_calibration(receipt, pin)
    return receipt, pin


def _inspect(receipt, pin):
    need(
        type(receipt) is dict and set(receipt) == {"contract", "index", *_KEYS},
        "Missing or unexpected calibration fields",
    )
    header = {k: receipt[k] for k in ("contract", "index")}
    need(digest(header) == pin, "Calibration seal mismatch")
    need(
        digest(header["contract"]) == digest(_contract()),
        "Wrong calibration contract or source",
    )
    index = header["index"]
    need(type(index) is dict and digest(index) == _INDEX, "Changed calibration index")
    rows = {}
    for section, expected in _KEYS.items():
        entries = receipt[section]
        need(
            type(entries) is list
            and all(type(x) is dict for x in entries)
            and tuple(x.get("key") for x in entries) == expected,
            f"Missing, duplicate or reordered {section}",
        )
        rows.update(zip(expected, entries, strict=True))
    damaged = [k for k, row in rows.items() if digest(row) != index[k]]
    return rows, damaged


def inspect_calibration(receipt, pin):
    """核对整份回执。逐项报告受损内容及直接使用它的请求。"""
    _, damaged = _inspect(receipt, pin)
    return dict(
        damaged=damaged,
        blocked=[q for q, keys in _USAGE.items() if set(keys).intersection(damaged)],
    )


def verify_calibration(receipt, pin):
    """全量验封。禁止从原始训练资料补算。"""
    report = inspect_calibration(receipt, pin)
    need(not report["damaged"], f"Damaged calibration: {report['damaged']}")
    return dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        thresholds=25,
        boundaries=2,
        frozen_threshold=receipt["contract"]["protocol"]["frozen_threshold"],
        synthetic_threshold=receipt["thresholds"][2]["threshold"],
        pin=pin,
    )


def parameters(receipt, pin, request):
    """复用指定用途的同版参数。主方案用冻结值，标定夹具值只用于工程核验。"""
    need(type(request) is str and request in _USAGE, "Unknown calibration request")
    rows, damaged = _inspect(receipt, pin)
    keys = _USAGE[request]
    bad = sorted(set(keys).intersection(damaged))
    need(not bad, f"Damaged calibration for {request}: {bad}")
    out = []
    for key in keys:
        row = rows[key]
        frozen = key == _MAIN and request != "1.3A"
        out.append(
            dict(
                key=key,
                role=row["role"],
                unit=row["unit"],
                alpha=row.get("alpha"),
                threshold=(
                    receipt["contract"]["protocol"]["frozen_threshold"]
                    if frozen
                    else row["threshold"]
                ),
                origin="frozen-protocol" if frozen else "synthetic-Verify",
            )
        )
    return dict(
        request=request,
        mode="synthetic-Verify",
        formal_eligible=False,
        pin=pin,
        items=out,
    )
