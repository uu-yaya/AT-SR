"""在原始 Formal 训练分数上标定单档 PAD，独立封存各档预测与评分。

fit 和 run 各自使用独立进程，调用方按本档设置 PAD-G。只复用封存的
观测、分数及判定资格。对照组与主档重新标定，1.3A 另保留原五档。
"""

from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from atsr.pad.missing_state_parser import PADState
from utils.io import need, now, read, save, sha
from . import formal_pad as pred, formal_pad_review as review, formal_pairs as pairs
from . import formal_pad_d1 as d1, formal_pad_d23 as d23, formal_pad_d4 as d4
from . import pad_contract as contract
from .inputs.build import fingerprint
from .pad_contract import checked_bytes, checked_json, ROOT
from .predict import calibration, pad_components as comp
from .preflight_calibration import _GLOBAL, _JOINT
from .scoring import pad_sweep

_ORIGINAL = "65d90e6b3bfb59e5b996f263ca722422160d5ab8a3a06d9960a9a663ebcb937b"
_ORIGINAL_G = 1.330834063894972
_VALIDATION = "5239e56df81954e6ee8063b35a3eb8ae6c92c9a13c97404e0a081d1cfc5567e5"
_TEST = "d4bb1e98e8b9ed5c3370ab9a37ecc28e1e1b2683ebe028305bdce13bbc081cd2"
_REGISTRATION = "380ad4e3d23403eab147729b16a5149cd408c07ac3622c90f6569f464739cfef"


def _original_detector():
    original = replace(
        contract.get_parameters("PAD-G"), target_percent=0.5, threshold=_ORIGINAL_G
    )
    return patch.object(contract, "get_parameters", return_value=original)


def _original(x):
    r = checked_json(x / "pad/calibration.json", _ORIGINAL)
    pin = read(x / "pad/calibration-pin.json")
    need(
        pin == dict(sha256=_ORIGINAL, index=fingerprint(r["index"]))
        and r["mode"] == "Formal"
        and r["split"] == "train"
        and r["condition"] == "C0"
        and (r["videos"], r["clips"], len(r["batches"])) == (31, 2720, 85)
        and r["numpy"] == np.__version__
        and all(sha(ROOT / path) == digest for path, digest in r["code"].items())
        and r["index"]
        == {q["key"]: fingerprint(q) for q in r["thresholds"] + r["boundaries"]},
        "Training provenance or implementation changed",
    )
    with _original_detector():
        need(contract.detector() == r["detector"], "Frozen PAD implementation mismatch")
    return r


def _training(x, folder, original):
    """先逐批验原始分数与旧报警，写出相同字段及本档报警供 D23 复查。"""
    samples = {}
    batches = []
    for i, pin in enumerate(original["batches"]):
        name = f"{i:04d}.npz"
        with np.load(
            BytesIO(checked_bytes(x / "pad/fit" / name, pin)), allow_pickle=False
        ) as f:
            data = dict(f)
        score, peak, can = (data[k] for k in ("score", "peak", "can"))
        need(
            score.shape == (32, 16, 12, 17)
            and score.dtype == np.float64
            and np.array_equal(data["alarm"], peak & (score > _ORIGINAL_G))
            and np.array_equal(
                peak,
                can
                & (score > data["pre_score"][:, :-2])
                & (score >= data["pre_score"][:, 2:]),
            ),
            "Frozen training score or alarm mismatch",
        )
        data["alarm"] = peak & (score > pred.G)
        fields = {k: data[k] for k in ("score", "peak", "can", *comp.GROUPS)}
        for key in comp.ABLATIONS:
            fields[key] = data[key + "_score"][:, 1:-1]
            fields[key + "_selected"] = data[key + "_selected"]
        for key, arr in fields.items():
            if i == 0:
                samples[key] = np.empty((2720, *arr.shape[1:]), dtype=arr.dtype)
            samples[key][32 * i : 32 * (i + 1)] = arr
        dest = folder / name
        with dest.open("xb") as stream:
            np.savez_compressed(stream, **data)
        batches.append(sha(dest))
    return samples, batches


def _fit_rows(data, profile):
    score, can, peak = (data[k] for k in ("score", "can", "peak"))
    common, joints = calibration.thresholds(
        *(a.reshape(-1, 17) for a in (score, can, peak)), profile
    )
    unit = profile["unit"]
    rows = [
        dict(key=k, role=role, unit=unit, **item)
        for keys, role, items in (
            (_GLOBAL, "global", common),
            (_JOINT, "joint", joints),
        )
        for k, item in zip(keys, items, strict=True)
    ]
    for key in comp.ABLATIONS:
        stats = calibration.calibrate(
            data[key],
            can,
            data[key + "_selected"],
            profile["joint_alpha"],
            filtered=key != "PeakFilter",
            witness=True,
        )
        rows.append(
            dict(
                key=key,
                role="ablation",
                unit="pixel" if key == "ScaleNorm" else unit,
                **stats,
            )
        )
    return rows


def _joint_reference(data, alpha):
    # 逐关节排序，独立复核线性分位数的相邻次序统计量及浮点插值方向。
    refs = []
    for j in range(17):
        mask = data["can"][..., j]
        scores = data["score"][..., j][mask]
        selected = data["peak"][..., j][mask]
        values = np.sort(np.where(selected, scores, 0.0))
        h = (len(values) - 1) * (1 - alpha)
        a, b = float(values[int(h)]), float(values[int(np.ceil(h))])
        t = h - int(h)
        refs.append(a + (b - a) * t if t < 0.5 else b - (b - a) * (1 - t))
    return refs


def _runtime(alpha):
    active = contract.get_parameters("PAD-G")
    need(
        0 < alpha < 1
        and active.threshold == pred.G
        and np.isclose(active.target_percent, 100 * alpha, rtol=1e-14, atol=0),
        "Runtime PAD-G does not match this grid point",
    )


def fit(x: Path, out: Path, alpha: float) -> float:
    start = perf_counter()
    _runtime(alpha)
    original = _original(x)
    root = out / "pad"
    folder = root / "fit"
    folder.mkdir(parents=True)
    data, batches = _training(x, folder, original)
    old = _fit_rows(data, original["profile"])
    need(old == original["thresholds"], "Original 25 thresholds do not reproduce")
    for row in original["boundaries"]:
        stats = comp.boundary(row["key"], data[row["key"]])
        need(
            all(row[k] == v for k, v in stats.items()), "Training group boundary drift"
        )
    levels = list(original["profile"]["global_alpha"])
    levels[2] = alpha
    profile = dict(original["profile"], global_alpha=levels, joint_alpha=alpha)
    rows = _fit_rows(data, profile)
    main = rows[2]
    checks = calibration.reference_check(
        [main],
        rows[5:22],
        dict(profile, global_alpha=[alpha]),
        "Formal",
        pred.G,
        _joint_reference(data, alpha),
    )
    need(
        checks["G"] == checks["J"] == "verified"
        and main["key"] == "G/3"
        and main["included"] == original["C0"]["observed"]
        and main["alarms"] == int((data["peak"] & (data["score"] > pred.G)).sum())
        and all(q["threshold"] == pred.G for q in old[:5] if q["alpha"] == alpha)
        and all(sha(folder / f"{i:04d}.npz") == h for i, h in enumerate(batches)),
        "Active training calibration disagreement",
    )
    record = dict(
        original,
        time=now(),
        profile=profile,
        detector=contract.detector(),
        checks=checks,
        code={**original["code"], "utils/experiment/grid_pad.py": sha(__file__)},
        batches=batches,
        thresholds=rows,
        index={q["key"]: fingerprint(q) for q in rows + original["boundaries"]},
        C0=dict(original["C0"], alarm=main["alarms"], UAR=main["rate"]),
        seconds=perf_counter() - start,
        grid=dict(
            alpha=alpha,
            original_calibration=_ORIGINAL,
            original_sweep=old[:5],
            original_thresholds_verified=len(old),
            training_only=True,
        ),
    )
    path = root / "calibration.json"
    save(path, record)
    save(
        root / "calibration-pin.json",
        dict(sha256=sha(path), index=fingerprint(record["index"])),
    )
    print(now(), "PAD fit", alpha, pred.G, sha(path), record["C0"], flush=True)
    return main["threshold"]


def _source_seal(x, split):
    # 对照原始实现、参数、日志、清单及全部分批。验证阶段只核预测摘要，不读旧评分。
    with (
        _original_detector(),
        patch.object(pred, "G", _ORIGINAL_G),
        patch.object(pred, "CAL", _ORIGINAL),
    ):
        source = review.seal(x / "pad", split)
    if split == "validation":
        # 原验证回执中 seal 字段的独立摘要。
        need(
            fingerprint(source)
            == "44e941f07957f5935ee861ccb4fbb610bb073cda289e1d69fee13be79714a15c",
            "Original validation predictions changed",
        )
    else:
        need(
            source == checked_json(x / "pad/test-seal.json", _TEST),
            "Original test predictions changed",
        )
    return source


def _frozen_records(x, source, c, d):
    split = source["split"]
    info = source["versions"][pairs.version_key(c, d)]
    folder, _ = pred._paths(x / "pad", split, c, d)
    manifest = checked_json(folder / "manifest.json", info["pin"])
    seen = set()
    for i, digest in enumerate(manifest["batches"]):
        payload = checked_bytes(folder / f"{i:04d}.npy.z", digest)
        n = min(pred.BATCH, info["count"] - pred.BATCH * i)
        for record in pred._unpack(payload, n):
            need(record["token"] not in seen, "Repeated original PAD token")
            seen.add(record["token"])
            yield record
    need(len(seen) == info["count"], "Incomplete source")


def _relabel(z):
    state = z["state"].copy()
    middle = state[2:18]
    peak, scores, can = (z[k] for k in ("peak", "score", "can"))
    need(
        np.array_equal(z["alarm"], peak & (scores > _ORIGINAL_G))
        and np.array_equal(middle == PADState.OBSERVED_ALARM, z["alarm"])
        and np.array_equal(middle == PADState.OBSERVED_NO_ALARM, can & ~z["alarm"]),
        "Source PAD state or alarms changed",
    )
    alarm = peak & (scores > pred.G)
    middle[can] = PADState.OBSERVED_NO_ALARM
    middle[alarm] = PADState.OBSERVED_ALARM
    z.update(state=state, alarm=alarm)


def _replay(rec, row, split, c, params):
    need(
        rec.pop("token") == row["token"],
        "Original score order differs from public input",
    )
    for name in ("B", "A") if "A" in rec else ("B",):
        _relabel(rec[name])
    z = rec["B"]
    decisions = rec["decisions"]
    if split == "validation":
        if c in pred.pad._SWEEP:
            rec["original_G3"] = decisions["G/3"]
        rec["decisions"] = pred.pad._decisions(z, c, params)
    elif c in pred.pad._COMPONENT:
        for q in params["1.2"][1:]:
            b = decisions[q["key"]]
            b["alarm"] = b["selected"] & (b["scores"] > q["threshold"])
        cuts = np.asarray([q["threshold"] for q in params["1.3B"][1:]])
        decisions["J"] = z["peak"] & (z["score"] > cuts)
        if c == "C4":
            decisions["fixed-off"] = z["can"] & (z["score"] > pred.G)
    return rec


def _predict(x, root, split):
    source = _source_seal(x, split)
    with (root / (split + ".log")).open("a", encoding="utf-8") as log:
        for c, d in pairs.versions(split):
            if split == "validation" and c == "C14":
                continue
            _, pin = pred._paths(root, split, c, d)
            if pin.exists():
                pred.manifest(root, split, c, d)
                continue
            records = _frozen_records(x, source, c, d)

            def produce(row, part, condition, params):
                return _replay(next(records), row, part, condition, params)

            # 仅替换分数来源，沿用正式公开输入、写盘、回读、逐条 _audit 和封存。
            with patch.object(pred, "_produce", produce), redirect_stdout(log):
                pred.run(root, split, c, d)
            need(next(records, None) is None, "Unused original scores")
            print(now(), "PAD", split, c, d, flush=True)
    return review.seal(root, split)


def _policies(original, main):
    """原五档独立保存。主档插入后按实际 α 排序，对已有档只保留一份。"""
    reference = {v["key"]: dict(v, preset=0.005) for v in original}
    active = {}
    for v in original:
        if v["alpha"] != main["alpha"]:
            k = "G/3-original" if v["key"] == "G/3" else v["key"]
            active[k] = dict(v, key=k, preset=main["alpha"])
    active["G/3"] = dict(main, preset=main["alpha"])
    return reference, dict(sorted(active.items(), key=lambda it: it[1]["alpha"]))


def _validation_member(m, rec, y, reference, active):
    z = rec["B"]
    alarms = rec["decisions"]
    need(np.array_equal(alarms["G/3"], z["alarm"]), "Active G/3 drift")
    original = {**alarms, "G/3": rec["original_G3"]}
    for k, q in reference.items():
        need(
            np.array_equal(original[k], z["peak"] & (z["score"] > q["threshold"])),
            "Unverified original 1.3A alarm",
        )
        if q["alpha"] == active["G/3"]["alpha"]:
            need(
                np.array_equal(original[k], z["alarm"]), "Different equal-alpha alarms"
            )
    merged = {
        k: (original["G/3"] if k == "G/3-original" else alarms[k]) for k in active
    }
    return dict(
        m,
        metrics=review.metrics(z, y, merged),
        detail=pad_sweep.detail(z, y, merged, active),
        reference_metrics=review.metrics(z, y, original),
        reference_detail=pad_sweep.detail(z, y, original, reference),
    )


def _validate(x, root, evidence, cal):
    """按 formal_pad_review 的关联与评分规则并列复核原五档和去重后的本轮档位。"""
    out = root / "evaluation/validation"
    out.mkdir(parents=True)
    reference, active = _policies(cal["grid"]["original_sweep"], cal["thresholds"][2])
    members, rounds, original_members, original_rounds, ab = [], [], [], [], []
    files = {}
    for c, d in pairs.versions("validation"):
        if c == "C14":
            continue
        batch, check = [], []
        for m, rec, y in review.linked(root, evidence, c, d):
            if "A" in rec:
                pair = review.pair(m, rec, y)
                pair["analysis"] = {
                    "metrics": review.pad_metrics.clip(m, rec["A"], rec["B"], y)
                }
                check.append(pair)
            if c != "C5":
                batch.append(_validation_member(m, rec, y, reference, active))
        if check:
            ab.append(
                dict(
                    condition=c,
                    draw=d,
                    count=len(check),
                    skip_A=sum(q["reject_a"] != 0 for q in check),
                    skip_B=sum(q["reject_b"] != 0 for q in check),
                    matched=sum(q["check"] == "matched" for q in check),
                    comparable=sum(
                        q["counts"][3] for q in check if q["check"] == "matched"
                    ),
                    neither_A_only_B_only_both=np.sum(
                        [q["counts"] for q in check], axis=0
                    ).tolist(),
                )
            )
            file = out / f"pairs-{c}-{d}.jsonl.gz"
            files[file.name] = review.compress(file, check)
        if not batch:
            continue
        file = out / f"sweep-{c}-{d}.jsonl.gz"
        files[file.name] = review.compress(file, batch)
        for prefix, collection, summaries, policies in (
            ("", members, rounds, active),
            ("reference_", original_members, original_rounds, reference),
        ):
            current = []
            for row in batch:
                detail = [
                    {k: v for k, v in cell.items() if k.startswith("new_")}
                    for cell in row[prefix + "detail"]
                ]
                current.append(
                    dict(
                        condition=c,
                        draw=d,
                        seed=row["seed"],
                        source_id=row["source_id"],
                        off_id=row["off_id"],
                        direction_id=row["direction_id"],
                        metrics=row[prefix + "metrics"],
                        detail=detail,
                    )
                )
            collection.extend(current)
            summaries.append(
                dict(
                    condition=c,
                    draw=d,
                    seed=batch[0]["seed"],
                    metrics=review.reduce_rates(current, policies),
                )
            )
    old = checked_json(x / "pad/evaluation/validation/report.json", _VALIDATION)
    sweep = pad_sweep.export(original_members, original_rounds, reference)
    grid = pad_sweep.export(members, rounds, active)
    need(
        sweep["combinations"] == 35
        and len(members) == len(original_members) == 5411
        and len(ab) == 7
        and grid["combinations"] == 7 * len(active)
        and original_rounds == old["rounds"]
        and sweep == old["figure_and_intervals"]
        and ab == old["consistency"],
        "Original five-level validation or matched grid failed",
    )
    train = cal["C0"]
    c0 = rounds[0]["metrics"]["G/3"]
    path = out / "report.json"
    save(
        path,
        dict(
            mode="Formal",
            split="validation",
            time=now(),
            seal=evidence,
            implementation=sha(__file__),
            review=sha(review.__file__),
            files=files,
            rounds=rounds,
            grid_figure_and_intervals=grid,
            reference_rounds=original_rounds,
            figure_and_intervals=sweep,
            reference_report=_VALIDATION,
            consistency=ab,
            c0_comparison=dict(
                training=train,
                validation={k: c0[k] for k in ("cov", "uar")},
                UAR_delta_pp=100 * (c0["uar"]["value"] - train["UAR"]),
            ),
        ),
    )
    return sha(path)


def run(x: Path, out: Path, alpha: float):
    _runtime(alpha)
    original = _original(x)
    root = out / "pad"
    pin = read(root / "calibration-pin.json")
    cal = checked_json(root / "calibration.json", pred.CAL)
    reg = checked_json(out / "registration.json", _REGISTRATION)
    checked_json(out / "protocol.json", reg["protocol_sha256"])
    need(
        pin == dict(sha256=pred.CAL, index=fingerprint(cal["index"]))
        and cal["grid"]["alpha"] == alpha
        and cal["grid"]["original_calibration"] == _ORIGINAL
        and cal["grid"]["original_sweep"] == original["thresholds"][:5]
        and cal["code"]["utils/experiment/grid_pad.py"] == sha(__file__)
        and cal["detector"] == contract.detector()
        and cal["thresholds"][2]["threshold"] == pred.G
        and all(
            q["alpha"] == alpha for q in [cal["thresholds"][2], *cal["thresholds"][5:]]
        ),
        "Unbound PAD grid calibration",
    )
    # 先完成两个划分的盲预测及逐批验封，再关联任何评分真值。
    validation = _predict(x, root, "validation")
    test = _predict(x, root, "test")
    path = root / "test-seal.json"
    save(path, test)
    d1.T_PIN = sha(path)
    d1.V_PIN = _validate(x, root, validation, cal)
    d23.V_PIN = d1.V_PIN
    d23.G = d4.G = pred.G
    d23.CAL = d4.CAL = pred.CAL
    d1.run(root, "validation")
    d23.validate_groups(root)
    d1.run(root, "test")
    d23.score(root)
    d4.run(root)
    files = [
        "evaluation/validation/D1/report.json",
        "evaluation/validation/boundaries.json",
        *(f"evaluation/test/{name}/report.json" for name in ("D1", "D23", "D4")),
    ]
    save(
        root / "grid-review.json",
        dict(
            time=now(),
            alpha=alpha,
            threshold=pred.G,
            calibration=pred.CAL,
            validation=d1.V_PIN,
            test=d1.T_PIN,
            implementation=sha(__file__),
            reports={name: sha(root / name) for name in files},
        ),
    )
