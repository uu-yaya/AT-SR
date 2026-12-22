"""合成封存先逐件验收，按三轮同一视频抽样计算 12 项区间。"""

from statistics import stdev

import numpy as np

from utils.io import need, save, sha, bits
from .. import recognition_contract as rc
from ..inputs.build import fingerprint
from ..mpgcn_verify import version
from . import recognition_bootstrap as bootstrap
from .recognition import measures, paired


def labels(columns):
    """合成评分端让每类只在两个视频出现，以验证缺类抽样保留。"""
    return {
        t: columns.index(v) % len(rc.CLASSES)
        for t, (_, v, _) in zip(rc.tokens(), rc.roster(), strict=True)
    }


def sealed(source, digest):
    entries = rc.index(source, digest)
    predictions = {}
    failed = {}
    for k, item in rc.expand(["intervals"]).items():
        try:
            rows = rc.load_piece(item, entries[k])
            predictions[k] = {r["token"]: r["prediction"] for r in rows}
        except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
            failed[k] = str(exc)
    need(not failed, f"Invalid interval sources: {failed}")
    return predictions


def mpca(y, pred):
    value = measures(y, pred)[0]["mpca_pct"]
    return None if value is None else value / 100


def rounds(cfg, predictions, truth):
    pairs = rc.comparisons(cfg)
    tokens = rc.tokens()
    y = np.array([truth[t] for t in tokens])
    left = np.empty((len(y), len(pairs), len(cfg["draws"])), dtype=bool)
    right = np.empty_like(left)
    details = []
    references: list[dict] = []
    for i, (condition, method) in enumerate(pairs):
        for d, draw in enumerate(cfg["draws"]):
            a = rc.name(method, condition, draw)
            b = rc.name(rc.FULL, condition, draw)
            p, q = (np.array([predictions[k][t] for t in tokens]) for k in (a, b))
            left[:, i, d] = p == y
            right[:, i, d] = q == y
            m = paired(y, p, q)
            details.append(
                dict(
                    comparison=i,
                    draw=draw,
                    a=a,
                    b=b,
                    n=len(y),
                    a_correct=m["left_correct"],
                    b_correct=m["right_correct"],
                    a_mca=m["left_correct"] / len(y),
                    b_mca=m["right_correct"] / len(y),
                    a_mpca=mpca(y, p),
                    b_mpca=mpca(y, q),
                    delta_pp=m["delta_accuracy_pp"],
                    pf=m["wrong_to_correct"],
                    nf=m["correct_to_wrong"],
                )
            )
            if i < 4:
                references.extend(
                    dict(
                        comparison=i,
                        draw=draw,
                        token=t,
                        member=member,
                        a=a,
                        b=b,
                        a_correct=bool(aa),
                        b_correct=bool(bb),
                    )
                    for t, member, aa, bb in zip(
                        tokens, rc.roster(), p == y, q == y, strict=True
                    )
                )
    return left, right, details, references


def summarize(data, order, details):
    den = 3 * data["sample_size"]
    results = []
    for j, (condition, a) in enumerate(order):
        lower, upper = bootstrap.endpoints(data["clip_net"][:, j], den)
        repeat = bootstrap.independent(data["weighted_net"][:, j], den)
        need((lower, upper) == repeat, f"Endpoint mismatch: {condition}, {a}")
        rs = [r for r in details if r["comparison"] == j]
        point = (
            100
            * sum(r["b_correct"] - r["a_correct"] for r in rs)
            / sum(r["n"] for r in rs)
        )
        results.append(
            dict(
                comparison=j,
                condition=condition,
                a=a,
                b=rc.FULL,
                point_pp=point,
                round_sd_pp=stdev(r["delta_pp"] for r in rs),
                bounds_pp=[float(lower), float(upper)],
                bounds_exact_pp=[str(lower), str(upper)],
                direction=bootstrap.direction(lower, upper),
            )
        )
    return results


def calculate(predictions, truth, *, sample=bootstrap.sample):
    """两类 Verify 仅共用计数和抽样，标签由各自验封入口传入。"""
    cfg = rc.config()
    videos = [v for _, v, _ in rc.roster()]
    columns = sorted(set(videos))
    a, b, details, refs = rounds(cfg, predictions, truth)
    order = rc.comparisons(cfg)
    settings, indices, counts = sample(columns)
    data = bootstrap.both(a, b, videos, indices, counts, columns)
    summaries = summarize(data, order, details)
    support = np.array(
        [
            [
                any(
                    truth[t] == k and v == video
                    for t, (_, v, _) in zip(rc.tokens(), rc.roster(), strict=True)
                )
                for k in range(len(rc.CLASSES))
            ]
            for video in columns
        ]
    )
    missing = ((counts @ support) == 0).any(axis=1)
    matrices = dict(
        indices=indices,
        counts=counts,
        columns=np.asarray(columns),
        missing_class=missing,
        **data,
    )
    report = dict(
        mode="synthetic-Verify",
        formal_eligible=False,
        needed=list(predictions),
        truth_sha256=fingerprint(truth),
        sampling=dict(
            **settings,
            numpy=np.__version__,
            columns=columns,
            indices_sha256=bits(indices),
            counts_sha256=bits(counts),
            dtype=indices.dtype.str,
            shape=list(indices.shape),
            config_sha256=bootstrap.SHA,
            multiplicities="counts",
            raw_positions="indices",
            positions="zero-based",
            interpolation=[[[249, 1], [250, 39]], [[9749, 39], [9750, 1]]],
            weight_sum=40,
        ),
        comparison_order=order,
        draw_order=cfg["draws"],
        rounds=details,
        comparisons=summaries,
        table59b=dict(
            summary=summaries[:4],
            rounds=details[:12],
        ),
        version=version(
            bootstrap.CONFIG,
            "utils/experiment/scoring/recognition.py",
            "utils/experiment/scoring/recognition_bootstrap.py",
            "utils/experiment/scoring/recognition_intervals.py",
        ),
    )
    return report, matrices, refs


def publish(out, report, matrices, refs, **pins):
    arrays = out / "replicates.npz"
    np.savez_compressed(arrays, **matrices)
    references = out / "table59b-pairs.json"
    save(references, refs)
    report["table59b"].update(pairs=references.name, pairs_sha256=sha(references))
    report.update(
        arrays=arrays.name,
        arrays_sha256=sha(arrays),
        array_sha256={k: bits(v) for k, v in matrices.items()},
    )
    target = out / "intervals.json"
    save(target, report)
    return dict(
        report=str(target),
        report_sha256=sha(target),
        **pins,
        predictions=len(report["needed"]),
        forward_calls=0,
        formal_eligible=False,
        replicates_checked=matrices["difference_pp"].size,
        endpoints_checked=2 * len(report["comparisons"]),
        paired_refs=len(refs),
        without_all_classes=int(matrices["missing_class"].sum()),
    )


def score(source, *, index_sha256, out):
    predictions = sealed(source, index_sha256)
    truth = labels(sorted({v for _, v, _ in rc.roster()}))
    report, matrices, refs = calculate(predictions, truth)
    report["index_sha256"] = index_sha256
    return publish(out, report, matrices, refs, index_sha256=index_sha256)
