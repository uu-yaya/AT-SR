"""表 59(a) 从逐片段得分出发。原始参照只观测一次，配对引用可跨条件或轮次。"""

from statistics import fmean, stdev

import numpy as np

from utils.io import need
from .. import recognition_contract as rc
from ..inputs.build import fingerprint as fp
from . import recognition
from .presentation_archive import MATRIX

CLEAN = rc.name(rc.CLEAN, "C0", None)


def aggregate(values):
    n = len(values)
    if any(v is None for v in values):
        return dict(n=0, mean=None, sd=None, reason="missing class")
    return dict(n=n, mean=fmean(values), sd=stdev(values) if n > 1 else None)


def member(case, scores, y):
    """同分取类别序中第一项。复核真实类得分及最强竞争类，保留八个未舍入分量。"""
    classes = range(len(scores))
    p = max(classes, key=scores.__getitem__)
    other = max((k for k in classes if k != y), key=scores.__getitem__)
    return dict(
        case=case,
        prediction=p,
        label=y,
        correct=p == y,
        competitor=other,
        true_score=scores[y],
        competitor_score=scores[other],
        margin=scores[y] - scores[other],
    )


def predictions(report, evidence):
    joint = evidence["source"]["entry"] == MATRIX
    tokens = rc.tokens()
    labels = evidence["labels"]
    values, metrics = {}, {}
    for name, cases in evidence["pieces"].items():
        records = report["records"][name]
        if joint:
            need(type(records) is list and len(records) == len(tokens), f"成员数量错误 {name}")
        else:
            need(records.keys() == set(tokens), f"匿名成员替换或缺失 {name}")
        pred = []
        expected = [
            [member(case, evidence["cases"][case]["scores"], y) for y in range(len(rc.CLASSES))]
            for case in cases
        ]
        for i, (token, template, y) in enumerate(
            zip(tokens, evidence["assignment"], labels, strict=True)
        ):
            r = records[i if joint else token]
            row = expected[template][y]
            if r != row or any(type(v) is not type(row[k]) for k, v in r.items()):
                raise ValueError(f"预测成员、标签或得分不一致 {name}/{i}/{rc.roster()[i]}")
            pred.append(row["prediction"])
        counts, matrix = recognition.measures(labels, pred, num_classes=len(rc.CLASSES))
        support = matrix.sum(axis=1)
        stats = dict(
            n=len(labels),
            correct=counts["correct"],
            matrix=matrix.tolist(),
            support=support.tolist(),
            mca=counts["correct"] / len(labels),
            mpca=float(np.mean(matrix.diagonal() / support)) if support.all() else None,
            undefined=np.flatnonzero(support == 0).tolist(),
        )
        need(fp(stats) == fp(report["metrics"][name]), f"评分指标不一致 {name}")
        metrics[name] = stats
        values[name] = pred
    return values, metrics


def flips(y, left, right):
    """两列按同一位置配对，返回整数及可回查到有序名册的成员下标。"""
    a, b = np.asarray(left), np.asarray(right)
    need(y.shape == a.shape == b.shape and len(y) > 0, "配对片段不完整")
    pf = np.flatnonzero((a != y) & (b == y)).tolist()
    nf = np.flatnonzero((a == y) & (b != y)).tolist()
    wrong = np.flatnonzero((a != y) & (b != y) & (a != b)).tolist()
    net = len(pf) - len(nf)
    counts = dict(
        n=len(y),
        left=int((a == y).sum()),
        right=int((b == y).sum()),
        pf=len(pf),
        nf=len(nf),
        changed=int((a != b).sum()),
        wrong_to_wrong=len(wrong),
        net=net,
        pp=100 * net / len(y),
    )
    need(net == counts["right"] - counts["left"], "翻转计数不闭合")
    return counts, dict(pf=pf, nf=nf, wrong_to_wrong=wrong)


def condition(c, draws, y, pred, metrics, original):
    rounds, indices = [], []
    for draw in [None] if c == "C0" else draws:
        raw = CLEAN if draw is None else rc.name(rc.RAW, c, draw)
        full = rc.name(rc.FULL, c, draw)
        loss, _ = flips(y, pred[CLEAN], pred[raw])
        gain, idx = flips(y, pred[raw], pred[full])
        total, _ = flips(y, pred[CLEAN], pred[full])
        rounds.append(
            dict(
                draw=draw,
                clean=CLEAN,
                raw=raw,
                full=full,
                raw_minus_clean=loss,
                full_minus_raw=gain,
                full_minus_clean=total,
                loss_pp=-loss["pp"],
                gain_pp=gain["pp"],
            )
        )
        indices.append(dict(draw=draw, **idx))
    summary = {
        stage: {m: aggregate([metrics[r[stage]][m] for r in rounds]) for m in ("mca", "mpca")}
        for stage in ("clean", "raw", "full")
    }
    for k in ("raw_minus_clean", "full_minus_raw", "full_minus_clean"):
        summary[k + "_pp"] = aggregate([r[k]["pp"] for r in rounds])
    summary["loss_pp"] = aggregate([r["loss_pp"] for r in rounds])
    for i, r in enumerate(rounds):
        need(fp(r) == fp(original["rounds"][i]), f"逐轮计数、条件或方向错误 {c}/{r['draw']}")
    row = dict(condition=c, rounds=rounds, summary=summary)
    need(fp(row) == fp(original), f"汇总或轮数错误 {c}")
    # P6 clean.n 是参与配对的引用次数。观测摘要单独按唯一预测份核算。
    row["paired_references"] = len(rounds)
    summary["clean"] = {m: aggregate([metrics[CLEAN][m]]) for m in ("mca", "mpca")}
    row["flip_indices"] = indices
    return row


def sampling(draws, y, pred, original):
    """按同一视频和片段逐轮比较 C4 减 C13，不要求抽到相同关节。"""
    rounds, pairs = [], []
    for draw in draws:
        pair = {"draw": draw}
        for stage, method in (("raw", rc.RAW), ("full", rc.FULL)):
            a, b = [rc.name(method, c, draw) for c in ("C13", "C4")]
            count, idx = flips(y, pred[a], pred[b])
            pair[stage] = dict(a=a, b=b, indices=idx, **count)
        r, f = pair["raw"]["net"], pair["full"]["net"]
        n = len(y)
        rounds.append(
            dict(
                draw=draw,
                n=n,
                raw_net=r,
                full_net=f,
                delta_net=f - r,
                raw_pp=100 * r / n,
                full_pp=100 * f / n,
                delta_pp=100 * (f - r) / n,
                abs_raw_pp=100 * abs(r) / n,
                abs_full_pp=100 * abs(f) / n,
                abs_change_pp=100 * (abs(f) - abs(r)) / n,
            )
        )
        pairs.append(pair)
    stats = {k: aggregate([r[k] for r in rounds]) for k in rounds[0] if k.endswith("_pp")}
    result = dict(
        direction="C4-C13",
        rounds=rounds,
        summary=stats,
        abs_mean_raw_pp=abs(stats["raw_pp"]["mean"]),
        abs_mean_full_pp=abs(stats["full_pp"]["mean"]),
    )
    need(fp(result) == fp(original), "C4 减 C13 的逐片段配对结果不一致")
    return dict(**result, paired=pairs)


def rebuild(report, evidence):
    cfg = rc.config()
    pred, metrics = predictions(report, evidence)
    y = np.asarray(evidence["labels"])
    order = cfg["table59a"]
    need(set(order) == report["table59a"].keys(), "条件缺少或多出")
    table = {c: condition(c, cfg["draws"], y, pred, metrics, report["table59a"][c]) for c in order}
    return dict(
        schema="atsr.presentation.recognition-main.v1",
        mode="synthetic-Verify",
        formal_eligible=False,
        order=order,
        split=rc.SPLIT,
        classes=list(rc.CLASSES),
        roster=rc.roster(),
        members=rc.tokens(),
        metrics=metrics,
        table59a=table,
        sampling_compare=sampling(cfg["draws"], y, pred, report["sampling_compare"]),
        excluded=[],
        unit="clip",
        direction="AT-SR - Unrepaired",
        **evidence,
    )
