"""只从 P6 联合回执核对 12 项区间。未请求区间的投影不打开这些文件。"""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from statistics import stdev

import numpy as np
import yaml

from utils.io import bits, need
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from ..pad_contract import ROOT, checked_bytes
from .presentation_59a import predictions
from .presentation_archive import document, open_archive
from .presentation_control_values import catalog, compare, match, members, row_map, sources

BOOT = "config/volleyball/recognition-bootstrap.yaml"
BOOT_SHA = "9b58b2dc6b32f8302fbe9f5747f0213bd55568cfdf4b8d6a00b905de02063df7"
SCORER = "577b1fb0ba6e53bd6cb3b27934771a99a5daadaed84288acf9a66d0f73496bae"


def bounds(net, denominator):
    """按 (n-1)p 插值，用整数分数保留边界零。"""
    need(len(net) == len(denominator) == 10000 and np.all(denominator > 0), "区间分母或次数错误")
    values = sorted(Fraction(100 * int(k), int(n)) for k, n in zip(net, denominator, strict=True))
    low = (values[249] + 39 * values[250]) / 40
    high = (39 * values[9749] + values[9750]) / 40
    return dict(
        bounds_exact_pp=[str(low), str(high)],
        bounds_pp=[float(low), float(high)],
        direction="increase" if low > 0 else "decrease" if high < 0 else "includes_zero",
    )


def replicate(left, right, sizes, indices):
    """从每视频双侧判对数 [视频, 比较, 轮] 累加所有抽中的片段，按三轮等权。"""
    n = sizes[indices].sum(axis=1)
    net = (right - left)[indices].sum(axis=1)
    totals = net.sum(axis=2)
    counts = np.stack([(indices == i).sum(axis=1) for i in range(len(sizes))], axis=1)
    weighted = counts @ (right - left).sum(axis=2)
    need(np.array_equal(totals, weighted) and (n > 0).all(), "逐轮净翻转或片段分母错误")
    return dict(
        sample_size=n,
        video_size=sizes,
        indices=indices,
        counts=counts,
        a_correct=left,
        b_correct=right,
        round_net=net,
        clip_net=totals,
        weighted_net=weighted,
        difference_pp=100 * totals / (left.shape[2] * n[:, None]),
    )


def verify_arrays(raw, expected, pins):
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        need(
            sorted(archive.files) == sorted(expected) == sorted(pins), "重采样矩阵缺失、重复或多出"
        )
        for k, arr in expected.items():
            actual = archive[k]
            need(actual.dtype == arr.dtype and actual.shape == arr.shape, f"重采样矩阵规格错误 {k}")
            if not np.array_equal(actual, arr):
                first = np.argwhere(actual != arr)[0].tolist()
                raise ValueError(f"重采样矩阵内容错误 {k}{first}")
            need(bits(actual) == pins[k], f"重采样矩阵摘要错误 {k}")


def verify_sample(ci, data, pairs, raw):
    cfg = yaml.safe_load(checked_bytes(ROOT / BOOT, BOOT_SHA))
    n = cfg["videos"]
    columns = sorted(rc.config()["video_sizes"])
    need(len(columns) == n and len(pairs) == 12 and len(data["draws"]) == 3, "区间规格错误")
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    indices = rng.integers(n, size=(cfg["draws"], n), dtype=np.int64)
    roster = np.asarray([k[1] for k in data["roster"]])
    membership = np.asarray([roster == video for video in columns], dtype=np.int64)
    labels = np.asarray(data["labels"])

    def correct(side):
        masks = (
            np.asarray([[data["predictions"][r[side]] for r in p["rounds"]] for p in pairs])
            == labels
        )
        return np.tensordot(membership, masks.astype(np.int64), axes=([1], [2]))

    arrays = replicate(correct("a"), correct("b"), membership.sum(axis=1), indices)
    support = membership @ np.eye(len(rc.CLASSES), dtype=np.int64)[labels]
    counts = arrays["counts"]
    arrays.update(columns=np.asarray(columns), missing_class=((counts @ support) == 0).any(axis=1))
    verify_arrays(raw, arrays, ci["array_sha256"])
    sampling = dict(
        **cfg,
        columns=columns,
        numpy=np.__version__,
        indices_sha256=bits(indices),
        counts_sha256=bits(counts),
        config_sha256=BOOT_SHA,
        shape=list(indices.shape),
        dtype=indices.dtype.str,
        positions="zero-based",
        raw_positions="indices",
        multiplicities="counts",
        weight_sum=40,
        interpolation=[[[249, 1], [250, 39]], [[9749, 39], [9750, 1]]],
    )
    match(ci, dict(sampling=sampling), "区间抽样登记")
    return arrays


def mpca(metric):
    # P6 区间档的 MPCA 先以百分数求类平均，再转比例。照原顺序核对浮点值。
    if metric["undefined"]:
        return None
    return float(np.mean(np.diag(metric["matrix"]) * 100 / np.asarray(metric["support"]))) / 100


def verify_round(data, index, key, r, refs, start):
    a, b = r["a"], r["b"]
    row = dict(
        key=key,
        comparison=index,
        a=a,
        b=b,
        draw=r["draw"],
        n=r["n"],
        a_correct=r["left"],
        b_correct=r["right"],
        delta_pp=r["pp"],
        a_mpca=mpca(data["metrics"][a]),
        b_mpca=mpca(data["metrics"][b]),
    )
    row.update(
        {
            k: r[k]
            for k in (
                "a_mca",
                "b_mca",
                "mpca_pp",
                "pf",
                "nf",
                "videos",
                "wrong_to_wrong",
                "changed",
            )
        }
    )
    if index < 4:
        paired = [
            dict(
                **m,
                comparison=index,
                comparison_key=key,
                member=m["key"],
                draw=r["draw"],
                a=a,
                b=b,
                label=data["labels"][j],
                a_prediction=data["predictions"][a][j],
                b_prediction=data["predictions"][b][j],
            )
            for j, m in enumerate(members(data, r))
        ]
        for j, item in enumerate(paired):
            need(fp(item) == fp(refs[start + j]), f"{key}/{r['draw']} 区间片段 {j} 错配")
        row.update(
            reference_start=start,
            references_sha256=fp(paired),
            table59b_references_sha256=r["references_sha256"],
        )
    return row


def verify_columns(ci, data, originals, arrays, pairs, refs):
    n = len(data["members"])
    draws = len(data["draws"])
    need(
        len(refs) == 4 * draws * n
        and len(ci["rounds"]) == 12 * draws
        and len(ci["comparisons"]) == 12,
        "区间片段、轮次或比较数错误",
    )
    result, rounds = [], []
    for index, pair in enumerate(pairs):
        key = pair["key"]
        rows = pair["rounds"]
        for r in rows:
            i = len(rounds)
            expected = verify_round(data, index, key, r, refs, i * n)
            match(ci["rounds"][i], expected, f"{key}/{r['draw']}")
            rounds.append(expected)
        summary = dict(
            key=key,
            comparison=index,
            condition=pair["condition"],
            a=pair["method"],
            b=rc.FULL,
            point_pp=100 * sum(r["net"] for r in rows) / (n * draws),
            round_sd_pp=stdev(r["pp"] for r in rows),
            mpca_pp=pair["mpca_pp"]["mean"],
            **bounds(arrays["round_net"][:, index, :].sum(axis=1), arrays["sample_size"] * draws),
        )
        match(ci["comparisons"][index], summary, key)
        match(originals[key], dict(interval=dict(status="synthetic-Verify", **summary)), key)
        result.append(summary)
    for name, span in (("table59b", slice(0, 4)), ("table62a", slice(4, 12))):
        match(
            ci[name],
            dict(summary=result[span], rounds=rounds[span.start * draws : span.stop * draws]),
            name,
        )
    return result, rounds


def rebuild(receipt, digest, seal, binding, doc, run):
    """从独立入口重开联合投影，只读 48 份。任何一列失败，整组停止发布。"""
    pins = run["intervals"]
    joint = catalog(rc.config())[2]
    names = rc.expand(["intervals"])
    need(len(names) == 48 and Path(pins["report"]).name == "intervals.json", "区间入口或投影错误")
    match(
        pins,
        dict(
            forward_calls=0,
            formal_eligible=False,
            predictions=48,
            replicates_checked=120000,
            endpoints_checked=24,
            paired_refs=12 * len(rc.tokens()),
        ),
        "联合回执",
    )
    ci = document(receipt.with_name("intervals.json"), pins["report_sha256"])
    need(fp(ci["version"]) == SCORER, "区间评分版本不符")
    match(
        ci,
        dict(
            mode="synthetic-Verify",
            formal_eligible=False,
            schema="atsr.recognition.synthetic.comparison.intervals.v1",
            arrays="replicates.npz",
            classes=rc.CLASSES,
            config_sha256=rc.CONFIG_SHA,
            needed=list(names),
            comparison_keys=list(joint),
            comparison_order=list(joint.values()),
            draw_order=rc.config()["draws"],
            **{
                k: pins[k]
                for k in ("seal_sha256", "grant_sha256", "binding_sha256", "replay_sha256")
            },
        ),
        "区间登记",
    )
    match(ci["table59b"], dict(pairs="table59b-pairs.json"), "表 59(b)")
    raw = checked_bytes(receipt.absolute().with_name("replicates.npz"), ci["arrays_sha256"])
    refs = document(receipt.with_name("table59b-pairs.json"), ci["table59b"]["pairs_sha256"])
    report, evidence = open_archive(receipt, digest, seal, binding, names=names)
    pred, stats = predictions(report, evidence)
    data = dict(
        members=rc.tokens(),
        roster=rc.roster(),
        draws=rc.config()["draws"],
        metrics=stats,
        predictions=pred,
        **evidence,
    )
    match(
        report,
        dict(
            intervals_sha256=pins["report_sha256"],
            table62_sources=sources(doc, data, rc.expand(["62"])),
        ),
        "联合评分表",
    )
    match(
        ci,
        dict(
            sources=sources(doc, data, names, interval=True),
            truth_sha256=fp(dict(zip(rc.tokens(), data["labels"], strict=True))),
        ),
        "区间预测或标签",
    )
    originals = row_map(report, True) | row_map(report, False)
    pairs = [compare(data, k, originals[k], *spec) for k, spec in joint.items()]
    arrays = verify_sample(ci, data, pairs, raw)
    match(pins, dict(without_all_classes=int(arrays["missing_class"].sum())), "缺类抽样")
    summaries, rounds = verify_columns(ci, data, originals, arrays, pairs, refs)
    return dict(
        schema="atsr.presentation.intervals.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        comparisons=summaries,
        rounds=rounds,
        sampling=ci["sampling"],
        pins=pins,
        array_sha256=ci["array_sha256"],
        arrays_sha256=ci["arrays_sha256"],
        version=ci["version"],
        paired_sha256=ci["table59b"]["pairs_sha256"],
        **data,
    ), raw
