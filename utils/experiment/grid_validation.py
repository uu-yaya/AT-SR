"""PAD 单档验证集识别。只在 23 份预测全部封存并复核后连接活动标签。"""

import csv
import json
from math import fsum
import zlib
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from atsr import pipeline
from utils.io import bits, need, now, sha
from . import cuda_data, formal_pairs as pairs, formal_pairs_source as fs
from . import formal_predict as predict, formal_transfer as transfer
from . import preflight_feature_numpy as features
from .formal_pad import PAIRS
from .formal_pairs_generate import PROTOCOL_PIN, REGISTRATION_PIN, AUDIT_PIN
from .inputs import manifests
from .inputs.build import fingerprint
from .pad_contract import checked_bytes, checked_json
from .predict import ofmr, sor_stage
from .predict.sor import full_alarm
from .scoring.detection import detection_metrics

P5 = "94b157a2b6f2e47dfed8ed5b824e234994380c7f40dc5603501b80e570ac948d"
N = pairs.SIZES["validation"]
FULL, NAIVE = "AT-SR", "Naive-Rep"
PLAN = [(c, d) for c, d in pairs.versions("validation") if c != "C14"] + [
    (c, d) for c in ("C6", "C7") for d in (1, 2, 3)
]


def _methods(c):
    return (FULL, NAIVE) if c in ("C0", "C5", "C6") else (FULL,)


def _registered_masks(root, pin):
    """输入准备只取正式抽样阶段的缺失清单 ID，不取偏移真值或活动标注。"""
    index = checked_json(root / "pins/validation-generated.json", pin["generated"])
    result = []
    for i, digest in enumerate(index["chunks"]):
        chunk = checked_json(root / "pins/validation" / f"{i:04d}.json", digest)
        name = f"private/common/{i:04d}.json.zlib"
        payload = checked_bytes(root / "validation" / name, chunk["files"][name])
        for item in json.loads(zlib.decompress(payload)):
            result.append([
                {r["purpose"]: k for k, r in trial["miss_id"].items()}
                for trial in item["sparse"]
            ])
    need(len(result) == N, "Missing validation masks")
    return result


def _sources(x):
    root = x / "pairs"
    pin = checked_json(root / "pins/validation.json", PAIRS["validation"])
    audit = checked_json(root / "source/audit.json", AUDIT_PIN)
    spec = audit["splits"]["validation"]
    roster = checked_json(root / "source/validation.json", spec["roster"])
    protocol = checked_json(x / "protocol.json", PROTOCOL_PIN)
    part = cuda_data._manifest(x / "train-input/bundle", transfer.MANIFEST)["validation"]
    need(
        pin["registration"] == REGISTRATION_PIN and pin["source"] == AUDIT_PIN
        and pin["quantitative"] == 10 * N and pin["state"] == "accepted"
        and manifests.protocol(x / "protocol.json", clean_only=False) == protocol
        and len(roster) == N == 773 and len(spec["videos"]) == 8
        and [[r["video"], r["anchor"]] for r in roster] == part["keys"],
        "Validation roster, seeds or split differ from Formal",
    )
    return roster, audit["registry"], protocol, _registered_masks(root, pin)


def _windows(x, c, d, roster, registry, protocol, masks):
    """C6/C7 共用同轮已封存 C4/C3 的偏移点、方向与落点。仅重建缺失。"""
    def public(condition):
        return pairs.iter_public(x / "pairs", "validation", condition, d)

    if c not in ("C6", "C7"):
        yield from public(c)
        return
    base = "C4" if c == "C6" else "C3"
    purpose = manifests.MASKS[c]
    seed = protocol["seeds"][d - 1]
    clean = pairs.iter_public(x / "pairs", "validation", "C0", None)
    for src, raw, shifted, ids in zip(roster, clean, public(base), masks, strict=True):
        clip = SimpleNamespace(**raw)
        key = dict(
            split="validation", video=src["video"], anchor=src["anchor"],
            source_id=src["source_id"], data=registry, protocol=protocol["version"],
            draw=d, purpose=purpose,
        )
        need(
            manifests.original_id(SimpleNamespace(version=registry), "validation",
                                  src["video"], clip) == src["source_id"]
            and src["anchor"] == raw["anchor"] == shifted["anchor"]
            and all(np.array_equal(raw[k], shifted[k]) for k in
                    ("observed", "occupied", "frames", "persons", "ball", "ball_frames")),
            "Unpaired validation windows",
        )
        record, mask = manifests.manifest(clip, key, seed)
        need(record["miss_id"] == ids[d - 1][purpose], "Mask differs from Formal screening")
        moved = np.any(shifted["xy"] != raw["xy"], axis=-1)
        need(int(moved.sum()) == src["N"] and not (mask & moved).any(),
             "Missing and offset points overlap or offset count changed")
        xy = shifted["xy"].copy()
        xy[mask] = 0
        token = fingerprint([c, shifted["token"], record["miss_id"], bits(xy)])
        yield dict(shifted, token=token, xy=xy, observed=raw["observed"] & ~mask)


def _check_rand(x, d, generated):
    """用 C5 与 C4 复核 C7 的同轮 Rand 掩码及其逐点对应关系。"""
    c4 = pairs.iter_public(x / "pairs", "validation", "C4", d)
    c5 = pairs.iter_public(x / "pairs", "validation", "C5", d)
    for a, b, r in zip(c4, c5, generated, strict=True):
        xy = a["xy"].copy()
        xy[~r["observed"]] = 0
        need(a["anchor"] == b["anchor"] == r["anchor"]
             and np.array_equal(b["observed"], r["observed"])
             and np.array_equal(xy, b["xy"]), "C5 replay failed")
        yield r


def _identity(obs):
    return dict(token=obs["token"], xy=bits(obs["xy"]), valid=bits(obs["observed"]),
                ball=bits(obs["ball"][10:30]), observed=int(obs["observed"].sum()))


def _features(obs, tau, methods):
    """修复只接收可观测输入。Naive-Rep 与完整方法共享同一份 PAD 轨迹。"""
    raw, valid, occ = obs["xy"], obs["observed"], obs["occupied"]
    ball = obs["ball"][10:30]
    result = pipeline.repair_window(raw, observed=valid, occupied=occ)
    pad = result.pad
    need(
        pad.parameters.profile == "PAD-G" and pad.parameters.threshold == tau
        and np.array_equal(pad.alarm, pad.peak & (pad.score > tau)),
        "Wrong PAD-G threshold in validation",
    )
    arrays = {}
    alarm = full_alarm(vars(pad))
    trace = dict(_identity(obs), methods={}, alarm=np.flatnonzero(alarm).tolist(),
                 can=np.packbits(pad.can).tobytes().hex())

    def add(method, xy, post_valid, remaining):
        post = features.build_features(xy, post_valid, remaining, occ, ball)[1]
        if method == FULL:
            need(np.array_equal(post, pipeline.recognition_features(result, ball)),
                 "Validation feature adapter mismatch")
        a = np.asarray(post, dtype=np.float32, order="C")
        need(a.shape == predict.SHAPE and np.isfinite(a).all(), "Invalid JVBM input")
        arrays[method] = a
        moved = np.linalg.norm(xy - raw, axis=-1) > 1e-6
        # 全部未报警观测保持原值。封存报警点上的最终坐标，可重建全部有效点。
        need(not ((xy != raw).any(-1) & valid & ~alarm).any(), "Unalarmed observation moved")
        trace["methods"][method] = dict(
            input=bits(a), final=bits(xy), changed=int((valid & moved).sum()),
            alarm_xy=xy[alarm].tolist(),
        )

    add(FULL, result.coordinates, result.post_valid, result.M_remain)
    if NAIVE in methods:
        z = vars(pad)
        offsets = sor_stage.compute(z, full_alarm(z), "O0")
        recovered = ofmr.recover(z, offsets["after_offsets"], offsets["accepted"], "M-A")
        add(NAIVE, recovered["coordinates"], recovered["post_valid"], recovered["M_remain"])
    return arrays, trace


def _predict_version(x, dest, net, tau, c, d, sources):
    roster = sources[0]
    stream = _windows(x, c, d, *sources)
    if c == "C7":
        stream = _check_rand(x, d, stream)
    windows = list(stream)
    key = pairs.version_key(c, d)
    input_pin = _seal(dest / "inputs" / f"{key}.json", [_identity(w) for w in windows])
    methods = _methods(c)
    inputs = {m: np.empty((N, *predict.SHAPE), np.float32) for m in methods}
    traces = []
    for i, (src, obs) in enumerate(zip(roster, windows, strict=True)):
        need(obs["anchor"] == src["anchor"] and bits(obs["ball"]) == src["ball"]["sha256"]
             and np.array_equal(obs["frames"], obs["ball_frames"][10:30]),
             "Wrong validation member or ball")
        arrays, trace = _features(obs, tau, methods)
        traces.append(trace)
        for m in methods:
            inputs[m][i] = arrays[m]
    tokens = [t["token"] for t in traces]
    outputs = {}
    for m in methods:
        with predict.only(x / "pairs/validation/public.json"):
            outputs[m] = predict.run(net, tokens, torch.from_numpy(inputs[m]))
    return dict(condition=c, draw=d, tau=tau, inputs=input_pin, traces=traces, predictions=outputs)


def _validate(doc, tau, c, d):
    trace = doc["traces"]
    tokens = [t["token"] for t in trace]
    need(doc["tau"] == tau and doc["condition"] == c and doc["draw"] == d
         and len(tokens) == len(set(tokens)) == N
         and set(doc["predictions"]) == set(_methods(c)), "Wrong validation version")
    for m, output in doc["predictions"].items():
        rows = output["rows"]
        scores = np.array([r["scores"] for r in rows], dtype=np.float32)
        need([r["member"] for r in rows] == tokens
             and output["inputs"] == [t["methods"][m]["input"] for t in trace]
             and len(output["physical_input"]) == 49
             and scores.shape == (N, 8) and np.isfinite(scores).all()
             and scores.argmax(1).tolist() == [r["prediction"] for r in rows],
             "Invalid sealed predictions or input identities")


def _seal(path, value):
    pin = fs.freeze(path, value)
    path.chmod(0o400)
    return pin


def _predict(x, dest, tau, sources):
    device = predict.settings()
    need(pipeline._config()["detector"]["threshold"] == tau, "Unbound PAD-G threshold")
    audit = checked_json(x / "p5-audit.json", P5)
    need(audit["epoch"] == 41 and audit["inputs_sha256"] == transfer.MANIFEST,
         "Unexpected MP-GCN epoch or validation input")
    folder = x / "t4" / transfer.REAL / "inference"
    net, stamp = predict.restore(folder, audit["identity_sha256"], audit["model_state"])
    pins = {}
    for c, d in PLAN:
        key = pairs.version_key(c, d)
        doc = _predict_version(x, dest, net, tau, c, d, sources)
        _validate(doc, tau, c, d)
        pins[key] = _seal(dest / "predictions" / f"{key}.json", doc)
        print(now(), "validation", key, pins[key], flush=True)
    need(predict.snapshot(net) == stamp and len(pins) == 16, "Model or plan changed")
    seal = dict(
        tau=tau, code=sha(__file__), pairs=PAIRS["validation"], protocol=PROTOCOL_PIN,
        seeds=sources[2]["seeds"], supplement={"C6": "C4 + Part-5f", "C7": "C3 + Rand"},
        roster=fingerprint(sources[0]), classes=list(cuda_data.CLASSES), device=device,
        manifest=transfer.MANIFEST, audit=P5, epoch=41, model=audit["model_sha256"],
        state=stamp["state"], pins=pins,
    )
    return _seal(dest / "sealed.json", seal)


def _point_metrics(obs, truth, trace):
    """以全部偏移点为误差分母。未报警、候选失败及拒绝写回的点也计入。"""
    valid = obs["observed"]
    shifted = truth["offset"]
    missing = truth["reference_observed"] & ~valid
    alarm = np.zeros_like(valid)
    alarm.flat[trace["alarm"]] = True
    can = np.unpackbits(np.frombuffer(bytes.fromhex(trace["can"]), np.uint8))
    counts = detection_metrics(
        frames=np.arange(2, 18), detection_domain=valid[2:18],
        can=can.reshape(valid[2:18].shape).astype(bool), alarm=alarm[2:18],
        reference_observed=truth["reference_observed"], missing=missing, offset=shifted,
    )
    rates = dict(
        tp=counts["rec"]["numerator"], alarms=counts["prec"]["denominator"],
        offsets=counts["rec"]["denominator"], untouched=counts["uar"]["denominator"],
        untouched_alarms=counts["uar"]["numerator"],
    )
    need(rates["alarms"] == rates["tp"] + rates["untouched_alarms"], "Wrong alarm count")
    scale = truth["scale"][np.nonzero(shifted)[1]]
    need(np.all(scale >= 5), "Invalid torso reference")
    by_method = {}
    for method, detail in trace["methods"].items():
        xy = obs["xy"].astype(np.float64)
        xy[alarm] = np.asarray(detail["alarm_xy"], dtype=float).reshape(-1, 2)
        changed = (np.linalg.norm(xy - obs["xy"], axis=-1) > 1e-6) & valid
        need(int(changed.sum()) == detail["changed"], "Invalid observed changes")
        err = np.linalg.norm(xy[shifted] - truth["reference"][shifted], axis=-1) / scale
        need(np.isfinite(err).all(), "Invalid normalized repair errors")
        by_method[method] = dict(rates, error_sum=fsum(err))
    return by_method


def _points(x, sources, doc):
    c, d = doc["condition"], doc["draw"]
    base = {"C6": "C4", "C7": "C3"}.get(c, c)
    labels = pairs.iter_truth(x / "pairs", "validation", base, d)
    public = _windows(x, c, d, *sources)
    rows = zip(sources[0], public, labels, doc["traces"], strict=True)
    for src_index, (src, obs, truth, trace) in enumerate(rows):
        expected = truth["token"]
        if c != base:
            mask_id = sources[3][src_index][d - 1][manifests.MASKS[c]]
            expected = fingerprint([c, expected, mask_id, bits(obs["xy"])])
        else:
            need(np.array_equal(obs["observed"], truth["reference_observed"] & ~truth["missing"]),
                 "Incorrect validation mask")
        need(
            obs["token"] == trace["token"] == expected
            and (src["video"], src["anchor"]) == (truth["video"], truth["anchor"])
            and all(trace[k] == v for k, v in _identity(obs).items()),
            "Wrong point metric binding",
        )
        yield _point_metrics(obs, truth, trace)


def _rates(stats):
    hits, n, alarms = (stats[k] for k in ("tp", "offsets", "alarms"))
    stats.update(
        accuracy=stats["correct"] / stats["n"],
        f1=2 * hits / (n + alarms) if n else None,
        recall=hits / n if n else None,
        precision=hits / alarms if n and alarms else None,
        uar=stats["untouched_alarms"] / stats["untouched"] if stats["untouched"] else None,
        nme_off=stats["error_sum"] / n if n else None,
    )
    if "observed" in stats:
        need(stats["observed"] == 3147380, "Wrong C0 UMR denominator")
        stats["umr"] = stats["changed"] / stats["observed"]


def _score(x, dest, tau, sources, pin):
    roster = sources[0]
    seal = checked_json(dest / "sealed.json", pin)
    need(seal["tau"] == tau and seal["roster"] == fingerprint(roster), "Seal mismatch")
    docs = {}
    for c, d in PLAN:
        key = pairs.version_key(c, d)
        doc = checked_json(dest / "predictions" / f"{key}.json", seal["pins"][key])
        _validate(doc, tau, c, d)
        inputs = checked_json(dest / "inputs" / f"{key}.json", doc["inputs"])
        need(len(inputs) == N and all(
            all(t[k] == val for k, val in i.items())
            for t, i in zip(doc["traces"], inputs, strict=True)
        ), "Unsealed validation input")
        docs[key] = doc
    need(sum(len(a["predictions"]) for a in docs.values()) == 23, "Incomplete predictions")

    labels = cuda_data.load_labels(x / "train-input/bundle", transfer.MANIFEST, "validation")
    targets = labels.tolist()
    methods, versions = {}, {}
    csv_file = StringIO()
    writer = csv.writer(csv_file)
    points = ["tp", "alarms", "offsets", "untouched", "untouched_alarms", "error_sum"]
    writer.writerow(["version", "method", "video", "anchor", "token", "label", "prediction",
                     "correct", "c0_changed", "c0_observed", "input_sha256", *points])
    for key, doc in docs.items():
        versions[key] = {}
        c = doc["condition"]
        rows = list(_points(x, sources, doc))
        for m, output in doc["predictions"].items():
            stats = dict(correct=0, n=N)
            if c == "C0":
                stats.update(changed=0, observed=0)
            for field in points:
                reduce = fsum if field == "error_sum" else sum
                stats[field] = reduce(row[m][field] for row in rows)
            for src, t, r, label, row in zip(
                roster, doc["traces"], output["rows"], targets, rows, strict=True
            ):
                correct = int(r["prediction"] == label)
                stats["correct"] += correct
                detail = t["methods"][m]
                if c == "C0":
                    stats["changed"] += detail["changed"]
                    stats["observed"] += t["observed"]
                writer.writerow([key, m, src["video"], src["anchor"], t["token"], label,
                                 r["prediction"], correct, detail["changed"] if c == "C0" else "",
                                 t["observed"] if c == "C0" else "", detail["input"],
                                 *(row[m][field] for field in points)])
            total = methods.setdefault(m, {}).setdefault(c, {})
            for k, v in stats.items():
                total[k] = total.get(k, 0) + v
            versions[key][m] = stats
    for group in (methods, versions):
        for results in group.values():
            for stats in results.values():
                _rates(stats)
    csv_pin = fs.freeze_file(dest / "clips.csv", lambda f: f.write(csv_file.getvalue().encode()))
    summary = dict(tau=tau, seal=pin, clips_sha256=csv_pin, methods=methods,
                   versions=versions, classes=seal["classes"], predictions=23 * N)
    _seal(dest / "summary.json", summary)
    return summary


def run(x: Path, out: Path, tau: float):
    """调用者先在本进程设置单档 PAD-G。准确率与 UMR 均用 0–1 比例。"""
    x, dest = x.resolve(), out.resolve() / "validation"
    need(not dest.is_relative_to(x), "Do not write to the original Formal run")
    sources = _sources(x)
    pin = _predict(x, dest, float(tau), sources)
    return _score(x, dest, float(tau), sources, pin)
