"""F05 对已验封的检测记录进行逐点计数。没有生成、检测、标定或模型调用。"""

from collections import defaultdict

import numpy as np

from utils.io import need
from utils.readers.anatomy import COCO, torso_scales
from .preflight import digest
from .preflight_pad import _AMPLITUDE, _COMPONENT, _SWEEP, _MODE
from .preflight_pairs import _array_id
from .inputs.offset_inputs import AMPLITUDES
from .scoring import (
    pad_ablation,
    pad_amplitude,
    pad_endpoints,
    pad_peak_cost,
    pad_policies,
    pad_sweep,
    pad_transitions,
)
from .scoring.detection import detection_metrics, aggregate_detection_metrics


def snapshot_private(private):
    """只复制 F03 的内建容器和数值数组，验封及评分共用同一份独立快照。"""

    def copy_value(value):
        # 不调用外部迭代器、容器子类或自定义复制钩子。
        if type(value) is dict:
            need(all(type(k) is str for k in value), "Wrong F03 field")
            return {k: copy_value(v) for k, v in value.items()}
        if type(value) is list:
            return [copy_value(v) for v in value]
        if type(value) is np.ndarray:
            need(value.dtype.kind in "biuf", "Wrong F03 array")
            copied = value.copy()
            copied.setflags(write=False)
            return copied
        need(
            value is None or type(value) in (str, int, float, bool),
            "Noncanonical F03 value",
        )
        return value

    need(
        type(private) is dict
        and all(type(k) is str for k in private)
        and set(private) == {"manifest", "observable", "evaluation"}
        and type(private["manifest"]) is dict
        and type(private["manifest"].get("rows")) is list
        and all(type(private[k]) is list for k in ("observable", "evaluation")),
        "Wrong F03 binding",
    )
    return copy_value(private)


def _members(seal, request, private):
    private = snapshot_private(private)
    manifest = private["manifest"]
    need(
        digest(manifest) == seal["source"]["manifest_pin"]
        and manifest["request"] == request,
        "Different F03 batch",
    )
    versions = request["versions"] * request["sample_size"]
    for rec, row, obs, truth, expected in zip(
        seal["rows"],
        manifest["rows"],
        private["observable"],
        private["evaluation"],
        versions,
        strict=True,
    ):
        need(
            row["token"] == rec["token"]
            and [row["condition"], row["draw"]] == expected
            and _array_id(obs) == row["observable_id"]
            and _array_id(truth) == row["truth_id"],
            "Wrong F03 token, condition, order or scoring source",
        )
        z = rec["B"]
        need(
            np.array_equal(obs["xy"], z["raw"])
            and np.array_equal(obs["ball"], rec["ball"])
            and np.array_equal(
                z["observed"], truth["reference_observed"] & ~truth["missing"]
            ),
            "Misaligned sealed observation",
        )
        yield rec, row, truth


def _rate(z, truth, alarm):
    return detection_metrics(
        frames=z["frames"],
        detection_domain=z["detection_domain"],
        can=z["can"],
        alarm=alarm,
        reference_observed=truth["reference_observed"],
        missing=truth["missing"],
        offset=truth["offset"],
    )


def transitions(a, b, offset):
    """人工偏移上的九格。行是无临时填补方案，列是完整 PAD。"""

    def states(z):
        need(not (z["alarm"] & ~z["can"]).any(), "Alarm outside eligibility")
        return z["can"][offset].astype(int) + z["alarm"][offset]

    grid = np.bincount(3 * states(a) + states(b), minlength=9).reshape(3, 3)
    need(int(grid.sum()) == int(offset.sum()), "Transition total")
    return dict(
        counts=grid.tolist(),
        recovered_missed=int(grid[0, 1]),
        loss=int(grid[2, :2].sum()),
        persistent_miss=int(grid[1, 1]),
        lost_hit=int(grid[2, 1]),
        lost_eligibility_after_hit=int(grid[2, 0]),
        total=int(grid.sum()),
    )


def _groups(c, z, truth, decisions, group):
    if not group or c not in {"C0", "C3", "C4"}:
        return None
    clean = (truth["reference_observed"] & ~truth["missing"] & ~truth["offset"])[2:18]
    if c == "C0":
        values = np.linalg.norm(z["reference_vector"][1:-1], axis=-1)
        return {
            k: pad_ablation.medsub(
                clean & mask[:, :, None],
                z["can"],
                z["score"],
                decisions["MedSub"]["scores"],
                z["alarm"],
                decisions["MedSub"]["alarm"],
            )[1]
            for k, mask in pad_ablation.classes(values, group["reference_norm"]).items()
        }
    scales, _ = torso_scales(truth["reference"], truth["reference_observed"], COCO)
    result = {}
    for label, slots in pad_ablation.classes(
        scales, group["reference_scale"], True
    ).items():
        mask = truth["offset"][2:18] & slots[None, :, None]
        background = clean & slots[None, :, None]
        result[label] = dict(
            offsets=int(mask.sum()),
            background=int(background.sum()),
            full_alerts=int((background & z["alarm"]).sum()),
            pixel_alerts=int((background & decisions["ScaleNorm"]["alarm"]).sum()),
            full_hits=int((mask & z["alarm"]).sum()),
            pixel_hits=int((mask & decisions["ScaleNorm"]["alarm"]).sum()),
        )
    return result


def _measure(rec, row, truth, params, group):
    z, d = rec["B"], rec["decisions"]
    c = row["condition"]
    offset = truth["offset"][2:18]
    background = (truth["reference_observed"] & ~truth["missing"] & ~truth["offset"])[
        2:18
    ]
    detail = dict(
        token=row["token"], member=row["source_id"], condition=c, draw=row["draw"]
    )
    rates = detail["metrics"] = {"B": _rate(z, truth, z["alarm"])}
    if row["split"] == "validation":
        if c in _SWEEP:
            policies = {v["key"]: v for v in params["1.3A"]}
            detail["sweep"] = pad_sweep.detail(z, truth, d, policies)
            rates.update({k: _rate(z, truth, d[k]) for k in policies})
        return detail
    if "A" in rec:
        a = rec["A"]
        rates["A"] = _rate(a, truth, a["alarm"])
        detail["transitions"] = transitions(a, z, offset)
        if c in ("C5", "C6"):
            points = pad_transitions.clip(row, a, z, truth)
            pad_transitions.verify(points, a, z, truth)
            detail["points"] = points
    if c in _COMPONENT:
        for item in params["1.2"][1:]:
            key = item["key"]
            rates[key] = _rate(z, truth, d[key]["alarm"])
        rates["G"] = rates["B"]
        rates["J"] = _rate(z, truth, d["J"])
        policies = dict(
            G=params["1.3B"][0],
            J={"threshold": np.array([v["threshold"] for v in params["1.3B"][1:]])},
        )
        detail["detail"] = pad_policies.clip(
            z, offset, background, z["alarm"], d["J"], policies
        )
        detail["groups"] = _groups(c, z, truth, d, group)
        if c == "C4":
            detail["peak"] = pad_peak_cost.clip(
                offset, background, z["can"], d["fixed-off"], z["alarm"]
            )
    if c in _AMPLITUDE or c in ("C5", "C6"):
        gate = params["1.4"][0]["threshold"]
        ordered = np.argwhere(truth["offset"].transpose(1, 2, 0)).tolist()
        states = [
            pad_amplitude.classify(float(x), bool(can), bool(peak), gate)
            for x, can, peak in zip(
                z["score"][offset], z["can"][offset], z["peak"][offset], strict=True
            )
        ]
        detail["outcomes"] = pad_amplitude.population(
            states, rates["B"]["rec"]["numerator"]
        )
        detail["direction_id"] = row["direction_id"]
        if c in ("C4", "C5", "C6"):
            endpoints = pad_endpoints.trace(z, truth["missing"], ordered)
            pad_endpoints.verify_index(endpoints, z, truth, ordered)
            detail["endpoints"] = endpoints
    return detail


def _paired(rows):
    grouped = defaultdict(dict)
    for rec, row, truth in rows:
        c = row["condition"]
        if c in _AMPLITUDE or c in ("C5", "C6"):
            grouped[row["source_id"], row["draw"]][c] = (row, truth)
    result = []
    for (member, draw), batch in grouped.items():
        base, truth = batch["C4"]
        for c in (*_AMPLITUDE, "C5", "C6"):
            row, other = batch[c]
            need(
                row["direction_id"] == base["direction_id"]
                and row["off_id"] == base["off_id"]
                and row["multiplier"] == AMPLITUDES[c]
                and np.array_equal(truth["offset"], other["offset"])
                and np.array_equal(truth["direction"], other["direction"]),
                "Unpaired amplitude or mask",
            )
        result.append(
            dict(
                member=member,
                draw=draw,
                direction_id=base["direction_id"],
                levels=[batch[c][0]["token"] for c in _AMPLITUDE],
            )
        )
    return result


def evaluate(seal, pin, request, private, group=None):
    """各条件轮次先合并原始点数再求比率。份数与实际抽取的片段数分列。"""
    rows = list(_members(seal, request, private))
    paired = _paired(rows) if request["split"] == "test" else []
    versions = defaultdict(list)
    for rec, row, truth in rows:
        versions[row["condition"], row["draw"]].append(
            _measure(rec, row, truth, seal["parameters"], group)
        )
    evidence = []
    matrix = defaultdict(list)
    for (c, draw), batch in versions.items():
        rates = {
            k: aggregate_detection_metrics(x["metrics"][k] for x in batch)
            for k in batch[0]["metrics"]
        }
        item = dict(condition=c, draw=draw, metrics=rates, members=batch)
        key = [c, draw]
        if request["split"] == "validation":
            if c in _SWEEP:
                matrix["1.3A"].append(key)
        else:
            if "A" in rates:
                matrix["1.1"].append(key)
                grid = np.sum([x["transitions"]["counts"] for x in batch], axis=0)
                need(
                    grid.sum()
                    == rates["A"]["rec"]["denominator"]
                    == rates["B"]["rec"]["denominator"]
                    and grid[2].sum() == rates["A"]["rec"]["numerator"]
                    and grid[:, 2].sum() == rates["B"]["rec"]["numerator"],
                    "Transition margins",
                )
                item["grid"] = grid.tolist()
                item["loss"] = int(grid[2, :2].sum())
                item["recovered_missed"] = int(grid[0, 1])
                item["persistent_miss"] = int(grid[1, 1])
            if c in _COMPONENT:
                matrix["1.2"].append(key)
                matrix["1.3B"].append(key)
                item["by_joint"] = pad_policies.aggregate(batch, COCO)
                if c == "C4":
                    item["fixed_peak"] = pad_peak_cost.summary(
                        [x["peak"] for x in batch]
                    )
            if "outcomes" in batch[0]:
                matrix["1.4"].append(key)
        evidence.append(item)
    p2 = set(
        tuple(k)
        for name, items in matrix.items()
        if name in ("1.2", "1.3B", "1.4")
        for k in items
    )
    return dict(
        mode=_MODE,
        formal_eligible=False,
        split=request["split"],
        pin=pin,
        versions=evidence,
        grouping=group,
        matrix=dict(matrix),
        p2_test_groups=len(p2),
        actual_records=len(rows),
        paired=paired,
    )
