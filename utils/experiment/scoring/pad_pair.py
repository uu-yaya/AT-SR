"""实验 1.1 的同点配对与完整窗口核验。只消费独立封存，不调用检测器。"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from utils.io import need, save, sha
from ..inputs import pad
from ..inputs.acceptance import compare
from ..pad_contract import arrays, attempt
from . import pad as scoring
from .pad_reports import Reports


def classify(condition, slots, finite, common):
    """C0 与 C4 按同一份扰动前人体计数分组，整窗无观测槽位不参加判定。"""
    if condition not in ("C0", "C4"):
        return "other", "not_applicable"
    if not finite:
        return "nonfinite", "nonfinite_input"
    active = [n for n in slots if n]
    if not active:
        return "empty", "no_original_observations"
    if not all(n == 20 * 17 for n in active):
        return "native_missing", "separate" if common else "no_comparable_centres"
    return "complete", "matched" if common else "no_comparable_centres"


def agree(name, x, y, info, src, record, *, start=0, joint=True):
    if np.array_equal(x, y, equal_nan=True):
        return
    compare(name + " shape", x.shape, y.shape)
    mismatch = (x != y) & ~(np.isnan(x) & np.isnan(y))
    index = tuple(int(i) for i in np.unravel_index(mismatch.argmax(), x.shape))
    diff = dict(info, field=name, A=str(x[index]), B=str(y[index]))
    if x.ndim == 1:
        diff.update(person=src["persons"][index[0]])
    else:
        t = index[0] + start
        diff.update(
            window_frame=t,
            source_frame=src["frames"][t],
            person=src["persons"][index[1]],
        )
        if x.ndim > 2:
            diff["joint" if joint else "component"] = index[2]
    record["difference"] = diff
    raise ValueError(
        f"Complete window difference at {name} in {info['sample']}: {index}"
    )


def complete(a, b, info, src, record):
    for name, start in (
        ("can", 2),
        ("score", 2),
        ("peak", 2),
        ("alarm", 2),
        ("hit", 2),
        ("score_valid", 1),
        ("pre_score", 1),
        ("reference_vector", 1),
        ("scale_valid_frames", 0),
        ("scale", 0),
    ):
        agree(
            name,
            a[name],
            b[name],
            info,
            src,
            record,
            start=start,
            joint=name != "reference_vector",
        )


def point_record(row, src, a, b, truth, folder, record):
    info = pad.member(row, src)
    reference = truth["reference_observed"]
    compare("slot observations", reference.sum((0, 2)).tolist(), src["slots"])
    frames = a["frames"]
    observed = reference & ~truth["missing"] & ~a["nonfinite"]
    domain = observed[frames]
    for data in (a, b):
        need(
            np.array_equal(data["observed"], observed)
            and np.array_equal(data["detection_domain"][frames], domain),
            "Detection domain differs from accepted input",
        )
        can, peak, alarm = (data[k] for k in ("can", "peak", "alarm"))
        need(
            all(
                v.dtype == bool and v.shape == domain.shape for v in (can, peak, alarm)
            ),
            "Wrong decision mask type or shape",
        )
        data["hit"] = alarm & truth["offset"][frames]
    code = np.where(
        domain, a["can"].astype(np.uint8) + 2 * b["can"].astype(np.uint8), 255
    ).astype(np.uint8)
    counts = np.bincount(code[domain], minlength=4).tolist()
    group, status = classify(
        row["condition"], src["slots"], not a["nonfinite"].any(), counts[3]
    )
    # 即使交集为空，也要先排除只有一侧可判定的错误。
    if group == "complete":
        complete(a, b, info, src, record)
    for data in (a, b):
        need(
            not (
                (data["can"] & ~domain)
                | (data["peak"] & ~data["can"])
                | (data["alarm"] & ~data["peak"])
            ).any(),
            "Expected alarm within peak, eligibility and detection domain",
        )
    path = folder / (info["token"] + ".npz")
    np.savez_compressed(
        path,
        token=a["token"],
        persons=a["persons"],
        joints=a["joints"],
        frames=frames,
        source_frames=a["source_frames"][frames],
        eligibility=code,
        alarm_a=a["alarm"],
        alarm_b=b["alarm"],
        hit_a=a["hit"],
        hit_b=b["hit"],
    )
    return dict(
        info,
        group=group,
        check=status,
        counts=counts,
        details=path.name,
        sha256=sha(path),
        reject_a=int(a["reject"]),
        reject_b=int(b["reject"]),
    )


def pair(run_a, run_b, private, rescore, reports=None, display_digits=None):
    dest = run_a.parent.parent / "pairs"
    dest.mkdir(exist_ok=True)
    runs = {"A": run_a, "B": run_b}
    with attempt(dest, "atsr-score") as record:
        record.update(
            rescore=rescore,
            runs={},
            implementation={
                "pad_pair.py": sha(__file__),
                "pad.py": sha(scoring.__file__),
            },
        )
        analysis = Reports(reports, display_digits, record) if reports else None
        need(
            analysis or display_digits is None,
            "Display precision requires --pad-report",
        )
        prepared, items, predictions = {}, {}, {}
        for scheme, run in runs.items():
            record["checking"] = scheme
            seal: dict = {}
            record["runs"][scheme] = seal
            prepared[scheme], items[scheme], predictions[scheme] = scoring.unseal(
                run,
                private if scheme == "A" else run.parent.parent / "private.json",
                seal,
            )
            compare("paired scheme", seal["detector"]["scheme"], scheme)
            compare("scope", seal["scope"], prepared[scheme]["config"]["scope"])
        a, b = record["runs"]["A"], record["runs"]["B"]
        compare(
            "frozen parameters",
            a["detector"]["parameters"],
            b["detector"]["parameters"],
        )
        for k in ("batch", "scope", "public_sha256", "expected"):
            compare(k, a[k], b[k])
        compare("members", prepared["A"]["members"], prepared["B"]["members"])
        # 请求顺序不决定成员身份。分别验证原请求，排序副本保留重复项检查和原回执。
        configs = []
        for side in ("A", "B"):
            spec = prepared[side]["config"]
            pad.validate(spec)
            configs.append(dict(spec, conditions=sorted(spec["conditions"])))
        compare("config", configs[0], configs[1])
        record.update(expected=a["expected"], scope=a["scope"], batch=a["batch"])
        with (
            pad.accepted(prepared["A"]["config"]) as (root, rows, originals, ref),
            TemporaryDirectory(dir=dest) as temporary,
        ):
            compare("P0 reference", a["batch"], ref)
            by_token: dict = {}
            for scheme, run in runs.items():
                record["checking"] = scheme
                scoring.verify_inputs(
                    run,
                    prepared[scheme],
                    items[scheme],
                    predictions[scheme],
                    root,
                    rows,
                    originals,
                    record["runs"][scheme],
                )
                record["runs"][scheme].pop("current")
                by_token[scheme] = {
                    p["token"]: p["sha256"] for p in predictions[scheme]
                }
                compare("unique tokens", len(by_token[scheme]), len(rows))
            record.pop("checking")
            folder = Path(temporary) / "verified"
            folder.mkdir()
            registered = {pad.token(row): row for row in rows}

            def reload_pair(token):
                data = {
                    k: arrays(run / (token + ".npz"), by_token[k][token])
                    for k, run in runs.items()
                }
                return data, scoring.truth_arrays(root, registered[token])

            members = []
            coverage: Counter = Counter()
            for row in rows:
                src = originals[row["source_id"]]
                token = pad.token(row)
                record["current"] = pad.member(row, src)
                digests = {k: by_token[k][token] for k in runs}
                data, truth = reload_pair(token)
                member = point_record(
                    row, src, data["A"], data["B"], truth, folder, record
                )
                member["predictions"] = digests
                if analysis:
                    analysis.add(member, data, truth)
                members.append(member)
                coverage[
                    (row["condition"], row["draw"], member["group"], member["check"])
                ] += 1
            record.pop("current")
            if analysis:
                analysis.publish(
                    folder, rows, configs[0]["conditions"], record, reload_pair
                )
            result = dict(
                record,
                ok=True,
                actual=len(members),
                members=members,
                eligibility={
                    "neither": 0,
                    "A_only": 1,
                    "B_only": 2,
                    "both": 3,
                    "outside": 255,
                },
                coverage=[
                    dict(condition=c, draw=d, group=g, check=h, clips=n)
                    for (c, d, g, h), n in coverage.items()
                ],
            )
            save(folder / "pairs.json", result)
            final = dest / uuid4().hex
            folder.rename(final)
        return final / "pairs.json"
