"""F05。准备端回放 F03，预测只收匿名观测和验封参数，评分先验封后关联。"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from utils.io import need
from . import preflight_calibration as fit, preflight_pairs as pairs
from .preflight import digest
from .preflight_sources import synthetic_view
from .inputs.acceptance import compare
from .inputs.manifests import content
from .pad_contract import ROOT, VISIBLE, arrays_id, detector
from .predict import pad_trace, pad_baseline, pad_components
from .scoring.pad_transitions import endpoint_mask

_MODE = "synthetic-Verify"
_AB = {"C0", "C1", "C2", "C4", "C5", "C6"}
_COMPONENT = {"C0", "C3", "C4", "C5", "C6"}
_SWEEP = {"C0", "C3", "C4"}
_AMPLITUDE = ("C8", "C9", "C3", "C10", "C11", "C12", "C4")


def _version():
    files = [
        Path(__file__),
        Path(pairs.__file__),
        Path(fit.__file__),
        Path(pad_components.__file__),
        ROOT / "utils/experiment/preflight_pair_contract.py",
    ]
    return digest(
        [
            detector("A"),
            detector("B"),
            [sha256(p.read_bytes()).hexdigest() for p in files],
        ]
    )


def _identity(value):
    if type(value) is np.ndarray:
        return content(value)
    if type(value) is dict:
        return {k: _identity(v) for k, v in value.items()}
    if type(value) is list:
        return [_identity(v) for v in value]
    return value


def _pin(value):
    return digest(_identity(value))


def prepare_pad(split, sample_size=1):
    """准备方保留第二项 F03 私有包，向预测方只交第一、三项。"""
    request = pairs.pair_request(split, sample_size=sample_size)
    view = synthetic_view("prepare", split)
    proof = pairs.synthetic_b2()
    private, manifest_pin = pairs.prepare_pairs(view, request, proof)
    public = pairs.replay_pairs(view, request, private, manifest_pin, proof)
    anchor = dict(
        mode=_MODE,
        formal_eligible=False,
        split=split,
        sample_size=sample_size,
        manifest_pin=manifest_pin,
        observable_pin=_pin(public),
        version=_version(),
    )
    return public, private, anchor


def _scope(anchor):
    need(
        type(anchor) is dict
        and set(anchor)
        == {
            "mode",
            "formal_eligible",
            "split",
            "sample_size",
            "manifest_pin",
            "observable_pin",
            "version",
        }
        and anchor["mode"] == _MODE
        and anchor["formal_eligible"] is False
        and anchor["version"] == _version(),
        "Wrong PAD input version",
    )
    for key in ("manifest_pin", "observable_pin"):
        v = anchor[key]
        need(
            type(v) is str and len(v) == 64 and set(v) <= set("0123456789abcdef"),
            "Unsealed input",
        )
    return pairs.pair_request(anchor["split"], sample_size=anchor["sample_size"])


def _parameters(split, receipt, pin):
    requests = (
        ("1.3A",)
        if split == "validation"
        else ("1.1", "1.2", "1.2-fixed", "1.3B", "1.4")
    )
    return {q: fit.parameters(receipt, pin, q)["items"] for q in requests}


def _verify_parameters(split, receipt, pin, params):
    # 依 F04 独立固定的 25+2 索引验整份回执，不能只相信生产端的用途子集。
    fit.verify_calibration(receipt, pin)
    sizes = (
        {"1.3A": 5}
        if split == "validation"
        else {"1.1": 1, "1.2": 4, "1.2-fixed": 1, "1.3B": 18, "1.4": 1}
    )
    need(
        type(params) is dict and params.keys() == sizes.keys(),
        "Missing or unexpected PAD parameter purpose",
    )
    for purpose, size in sizes.items():
        expected = fit.parameters(receipt, pin, purpose)["items"]
        need(len(expected) == size, "Incomplete PAD calibration levels")
        compare("PAD parameters " + purpose, params[purpose], expected)


def _trace(row, scheme):
    function = pad_baseline.baseline if scheme == "A" else pad_trace.trace
    z = function(row["xy"], observed=row["observed"], occupied=row["occupied"])
    values = {k: np.asarray(row[k]) for k in VISIBLE}
    return dict(
        z,
        token=np.asarray(row["token"]),
        scheme=np.asarray(scheme),
        joints=np.arange(17),
        restricted_id=np.asarray(arrays_id(values)),
        persons=row["persons"].copy(),
        source_frames=row["frames"].copy(),
        anchor=values["anchor"],
    )


def _decisions(z, c, params):
    if "1.3A" in params:
        if c not in _SWEEP:
            return {}
        return {
            r["key"]: z["peak"] & (z["score"] > r["threshold"]) for r in params["1.3A"]
        }
    if c not in _COMPONENT:
        return {}
    out = {}
    for item in params["1.2"][1:]:
        name = item["key"]
        variant = pad_components.variant(z, name)
        need(np.array_equal(variant["can"], z["can"]), "Different component mask")
        scores = variant["scores"][1:-1].copy()
        select = variant["selected"].copy()
        out[name] = dict(
            scores=scores,
            edge_scores=variant["scores"][[0, -1]].copy(),
            selected=select,
            alarm=select & (scores > item["threshold"]),
        )
    cuts = np.array([r["threshold"] for r in params["1.3B"][1:]])
    out["J"] = z["peak"] & (z["score"] > cuts)
    if c == "C4":
        out["fixed-off"] = z["can"] & (z["score"] > params["1.2-fixed"][0]["threshold"])
    return out


def seal_pad(public, anchor, calibration_receipt, calibration_pin):
    """先核有序公开输入和 F04 回执。返回合成预测快照与独立保存的摘要。"""
    request = _scope(anchor)
    versions = request["versions"] * request["sample_size"]
    need(
        type(public) is dict
        and set(public) == {"mode", "formal_eligible", "rows"}
        and public["mode"] == _MODE
        and public["formal_eligible"] is False
        and type(public["rows"]) is list
        and len(public["rows"]) == len(versions)
        and _pin(public) == anchor["observable_pin"],
        "Unverified anonymous observations",
    )
    tokens = set()
    for item in public["rows"]:
        need(
            set(item) == VISIBLE | {"ball", "token"} and item["token"] not in tokens,
            "Unexpected public fields or duplicate token",
        )
        tokens.add(item["token"])
    receipt = deepcopy(calibration_receipt)
    params = _parameters(request["split"], receipt, calibration_pin)
    _verify_parameters(request["split"], receipt, calibration_pin, params)
    records = []
    for row, (c, _) in zip(public["rows"], versions, strict=True):
        full = _trace(row, "B")
        rec = dict(
            token=row["token"],
            ball=row["ball"].copy(),
            B=full,
            decisions=_decisions(full, c, params),
        )
        if request["split"] == "test" and c in _AB:
            rec["A"] = _trace(row, "A")
        records.append(rec)
    need(_pin(public) == anchor["observable_pin"], "PAD changed its input")
    seal = dict(
        mode=_MODE,
        formal_eligible=False,
        source=deepcopy(anchor),
        calibration_pin=calibration_pin,
        calibration_receipt=receipt,
        parameters=params,
        rows=records,
    )
    return seal, _pin(seal)


def _source(z):
    visible = dict(
        xy=z["raw"],
        observed=z["observed"],
        occupied=z["occupied"],
        persons=z["persons"],
        frames=z["source_frames"],
        anchor=z["anchor"],
    )
    identity = arrays_id(visible)
    need(
        z["restricted_id"].item() == identity
        and np.array_equal(z["joints"], np.arange(17)),
        "PAD restricted input identity differs",
    )
    return identity


def _check_trace(z, scheme, gate):
    obs = z["observed"]
    centre = np.arange(2, 18)
    five = np.stack([obs[centre + d] for d in range(-2, 3)], axis=-1)
    valid = np.isfinite(z["pre_score"])
    can = obs[centre] & valid[:-2] & valid[1:-1] & valid[2:]
    if scheme == "A":
        can &= five.all(axis=-1)
    left, middle, right = z["pre_score"][:-2], z["pre_score"][1:-1], z["pre_score"][2:]
    peak = can & (middle > left) & (middle >= right)
    need(
        np.array_equal(z["frames"], centre)
        and np.array_equal(z["score_frames"], np.arange(1, 19))
        and np.array_equal(z["frame_in_scope"], np.isin(np.arange(20), centre))
        and np.array_equal(z["score_valid"], valid)
        and np.array_equal(z["five_frame_observed"], five)
        and np.array_equal(
            z["detection_domain"], obs & z["frame_in_scope"][:, None, None]
        )
        and np.array_equal(can, z["can"])
        and np.array_equal(z["peak"], peak)
        and np.array_equal(z["alarm"], peak & (middle > gate))
        and np.array_equal(
            z["score"], np.where(obs[centre], middle, np.nan), equal_nan=True
        ),
        "Wrong PAD eligibility, score or alarm",
    )
    if scheme == "B":
        endpoint_mask(z)


def _verify_decisions(rec, c, params):
    z = rec["B"]
    outputs = rec["decisions"]
    if "1.3A" in params:
        expected = params["1.3A"] if c in _SWEEP else []
        need(
            set(outputs) == {item["key"] for item in expected},
            "Wrong sensitivity scope",
        )
        for item in expected:
            need(
                np.array_equal(
                    outputs[item["key"]], z["peak"] & (z["score"] > item["threshold"])
                ),
                "Unverified sensitivity mask",
            )
        return
    expected = {"J", *pad_components.ABLATIONS} if c in _COMPONENT else set()
    if c == "C4":
        expected.add("fixed-off")
        need(
            "fixed-off" in outputs
            and np.array_equal(
                outputs["fixed-off"],
                z["can"] & (z["score"] > params["1.2-fixed"][0]["threshold"]),
            ),
            "Wrong fixed peak mask",
        )
    need(set(outputs) == expected, "Wrong ablation coverage")
    if c not in _COMPONENT:
        return
    thresholds = np.asarray([v["threshold"] for v in params["1.3B"][1:]])
    need(
        thresholds.shape == (17,)
        and np.array_equal(outputs["J"], z["peak"] & (z["score"] > thresholds)),
        "Inconsistent joint decisions",
    )
    for item in params["1.2"][1:]:
        branch = outputs[item["key"]]
        need(
            type(branch) is dict
            and set(branch) == {"scores", "edge_scores", "selected", "alarm"},
            "Missing component score context",
        )
        scores, edges = branch["scores"], branch["edge_scores"]
        mask, alarm = branch["selected"], branch["alarm"]
        can = z["can"]
        need(
            scores.dtype == edges.dtype == np.float64
            and scores.shape == can.shape
            and edges.shape == (2, *can.shape[1:])
            and mask.dtype == alarm.dtype == bool,
            "Wrong component score layout",
        )
        # 中心只覆盖 2–17 帧。额外验 1、18 帧，避免把窗口首尾当成单侧峰。
        before = np.concatenate((edges[:1], scores, edges[1:]), axis=0)
        need(
            np.array_equal(np.isfinite(before), z["score_valid"]),
            "Wrong component score availability",
        )
        if item["key"] == "PeakFilter":
            need(
                np.array_equal(before, z["pre_score"], equal_nan=True),
                "Wrong unfiltered scores",
            )
            selected = can
        else:
            selected = can & (scores > before[:-2]) & (scores >= before[2:])
        need(
            np.array_equal(mask, selected)
            and np.array_equal(alarm, selected & (scores > item["threshold"])),
            "Inconsistent ablation peak or alarm",
        )


def verify_pad(seal, pin):
    """只读验封，不访问训练观测、扰动清单或评价参照。"""
    need(
        type(seal) is dict
        and type(pin) is str
        and set(seal)
        == {
            "mode",
            "formal_eligible",
            "source",
            "calibration_pin",
            "calibration_receipt",
            "parameters",
            "rows",
        }
        and seal["mode"] == _MODE
        and seal["formal_eligible"] is False
        and _pin(seal) == pin,
        "Unsealed or damaged PAD",
    )
    request = _scope(seal["source"])
    _verify_parameters(
        request["split"],
        seal["calibration_receipt"],
        seal["calibration_pin"],
        seal["parameters"],
    )
    gate = detector("B")["parameters"]["threshold"]
    seen = set()
    restored = []
    for rec, (c, _) in zip(
        seal["rows"], request["versions"] * request["sample_size"], strict=True
    ):
        both = request["split"] == "test" and c in _AB
        need(
            ("A" in rec) == both and rec["token"] not in seen,
            "Wrong PAD method or member",
        )
        seen.add(rec["token"])
        identities = set()
        for scheme in ("A", "B") if both else ("B",):
            z = rec[scheme]
            need(
                z["token"].item() == rec["token"] and z["scheme"].item() == scheme,
                "Misbound trace",
            )
            identities.add(_source(z))
            _check_trace(z, scheme, gate)
        need(len(identities) == 1, "Different A/B source observations")
        _verify_decisions(rec, c, seal["parameters"])
        z = rec["B"]
        restored.append(
            dict(
                token=rec["token"],
                persons=z["persons"],
                frames=z["source_frames"],
                anchor=z["anchor"].item(),
                xy=z["raw"],
                observed=z["observed"],
                occupied=z["occupied"],
                ball=rec["ball"],
            )
        )
    need(
        _pin(dict(mode=_MODE, formal_eligible=False, rows=restored))
        == seal["source"]["observable_pin"],
        "Source content differs from F03",
    )
    return request


def pad_handoff(seal, pin):
    """向下游交付完整 PAD 轨迹与同件原始球的独立副本。"""
    verify_pad(seal, pin)
    return {
        r["token"]: dict(trace=deepcopy(r["B"]), ball=r["ball"].copy())
        for r in seal["rows"]
    }


def verify_full_pad(seal, pin):
    """F06 的只读输入，按匿名 token 索引。"""
    return {k: r["trace"] for k, r in pad_handoff(seal, pin).items()}


def score_pad(seal, pin, load_private, *, load_calibration=None):
    """先验封所有预测再调用无参私有读取器。评分代码无预测、标定或模型调用。"""
    from .preflight_pad_score import evaluate

    snapshot = deepcopy(seal)
    request = verify_pad(snapshot, pin)
    group = None
    if request["split"] == "test":
        need(callable(load_calibration), "Missing grouping calibration receipt")
        values = fit.parameters(
            load_calibration(), snapshot["calibration_pin"], "grouping"
        )
        group = {item["key"]: item["threshold"] for item in values["items"]}
    return evaluate(snapshot, pin, request, load_private(), group)


def verify_report(report, seal, pin, load_private, *, load_calibration=None):
    """逐项重建计数、分母、配对与分组，拒绝变更报告。"""
    rebuilt = score_pad(seal, pin, load_private, load_calibration=load_calibration)
    need(
        digest(report) == digest(rebuilt),
        "PAD report differs from sealed members or denominators",
    )
    return rebuilt
