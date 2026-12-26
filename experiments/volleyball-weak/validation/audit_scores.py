"""WS-41 验证集评分复核。仅使用封存分数、真值掩码、阈值与待核对的两份表。"""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


_CLIPS = 773
_CASES = [("clean", "C0", 0)] + [
    (sampling, condition, draw)
    for sampling in ("ws_p999", "position_uniform", "fs_p999")
    for draw in (1, 2, 3)
    for condition in ("C3", "C4")
]
_SHAPE = (len(_CASES), 37, 12, 17)
_RATES = ("cov", "rec", "prec", "uar")
_TOL = 1e-12


def _check(valid, message):
    if not valid:
        raise ValueError(f"WS-41 audit: {message}")


def _grid(arms):
    keys, cuts = [], []
    for arm in arms:
        method, alpha = arm["method"], arm["alpha"]
        _check(method in ("G", "J", "FS-G"), f"unknown method {method}")
        if method == "FS-G":
            _check(alpha is None, "FS-G must have no alpha")
        else:
            _check(
                type(alpha) in (float, int) and 0 < alpha < 1, f"invalid alpha {alpha}"
            )
        x = np.asarray(arm["threshold"])
        _check(
            x.shape == ((17,) if method == "J" else ())
            and x.dtype.kind in "iuf"
            and np.isfinite(x).all()
            and (x >= 0).all(),
            f"invalid threshold {arm}",
        )
        cuts.append(np.broadcast_to(x, (17,)))
        keys.append((method, alpha))
    levels = {a for m, a in keys if m == "G"}
    _check(
        len(keys) == len(set(keys)) == 27
        and ("FS-G", None) in keys
        and levels == {k / 1000 for k in (1, 2, 5, *range(10, 21))}
        and levels - {0.001, 0.002} == {a for m, a in keys if m == "J"},
        "incomplete threshold grid",
    )
    return keys, np.asarray(cuts, dtype=np.float64)


def _counts(work, cuts, clips):
    """按全部位置逐一判定。各组共用中心域，覆盖率和召回率的分母不随阈值改变。"""
    paths = [f"{i:04d}.npz" for i in range(clips)]
    for sub in ("sealed", "truth"):
        _check(
            sorted(p.name for p in (work / sub).glob("*.npz")) == paths,
            f"incomplete or extra {sub} files",
        )

    domain_n = 0
    targets = np.zeros(len(_CASES), dtype=np.int64)
    included = np.zeros_like(targets)
    tp = np.zeros((len(_CASES), len(cuts)), dtype=np.int64)
    fp = np.zeros_like(tp)
    for name in paths:
        with np.load(work / "sealed" / name, allow_pickle=False) as z:
            score, can, peak = z["score"], z["can"], z["peak"]
        with np.load(work / "truth" / name, allow_pickle=False) as z:
            domain, truth = z["domain"], z["truth"]
        _check(
            score.shape == can.shape == peak.shape == truth.shape == _SHAPE
            and domain.shape == _SHAPE[1:],
            f"{name} wrong axes",
        )
        _check(
            score.dtype.kind == "f"
            and can.dtype == peak.dtype == truth.dtype == domain.dtype == np.bool_,
            f"{name} wrong dtype",
        )
        _check(
            not (truth & ~domain).any()
            and not truth[0].any()
            and np.array_equal(truth[1::2], truth[2::2]),
            f"{name} invalid paired masks",
        )
        _check(
            not (can & ~domain).any()
            and not (peak & ~can).any()
            and np.isfinite(score[can]).all()
            and (score[can] >= 0).all(),
            f"{name} invalid decision domain or peak",
        )

        domain_n += int(domain.sum())
        targets += truth.sum(axis=(1, 2, 3))
        included += can.sum(axis=(1, 2, 3))
        # 全量广播为 [输入版本, 方案, 中心帧, 槽位, 关节]，不依赖主程序的稀疏报警索引。
        alarms = score[:, None] > cuts[None, :, None, None, :]
        alarms &= (can & peak)[:, None]
        tp += np.count_nonzero(alarms & truth[:, None], axis=(2, 3, 4))
        fp += np.count_nonzero(alarms & ~truth[:, None], axis=(2, 3, 4))
    return domain_n, targets, included, tp, fp


def _ratio(a, b):
    return a / b if b else None


def _metrics(counts, arms):
    domain, targets, included, tp, fp = counts
    rounds, groups = {}, {}
    for i, (sampling, condition, draw) in enumerate(_CASES):
        for j, (method, alpha) in enumerate(arms):
            hit, false = int(tp[i, j]), int(fp[i, j])
            n, eligible = int(targets[i]), int(included[i])
            alarms = hit + false
            rate = dict(
                cov=_ratio(eligible, domain),
                rec=_ratio(hit, n),
                prec=_ratio(hit, alarms) if condition != "C0" else None,
                uar=_ratio(false, domain - n),
            )
            key = (sampling, condition, method, alpha)
            rounds[key + (draw,)] = dict(
                domain=domain,
                included=eligible,
                targets=n,
                tp=hit,
                fp=false,
                fn=n - hit,
                alarms=alarms,
                **rate,
            )
            groups.setdefault(key, []).append(rate)
    summary = {}
    for key, rows in groups.items():
        result = {}
        for field in _RATES:
            values = [r[field] for r in rows if r[field] is not None]
            mean = _ratio(math.fsum(values), len(values))
            result[field] = mean
            if field != "cov":
                result[field + "_sd"] = (
                    math.sqrt(
                        math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
                    )
                    if len(values) >= 2
                    else None
                )
        summary[key] = result
    return rounds, summary


def _compare(data, expected, *, rounds):
    table = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    fields = table.fieldnames or []
    _check(len(set(fields)) == len(fields), "duplicate CSV headers")
    seen, max_error = set(), 0.0
    for row in table:
        _check(None not in row and None not in row.values(), "malformed CSV row")
        alpha = float(row["alpha"]) if row["alpha"] else None
        key = (row["sampling"], row["condition"], row["method"], alpha)
        if rounds:
            key += (int(row["draw"]),)
        _check(
            key in expected and key not in seen, f"unexpected or duplicate entry {key}"
        )
        seen.add(key)
        for field, value in expected[key].items():
            raw = row[field]
            where = f"{key} {field}: got {raw!r}, expected {value}"
            if value is None:
                _check(raw == "", where)
            elif type(value) is int:
                _check(int(raw) == value, where)
            else:
                observed = float(raw)
                error = abs(observed - value)
                _check(0 <= observed <= 1 and error <= _TOL, where)
                max_error = max(max_error, error)
    _check(seen == set(expected), f"missing {len(expected) - len(seen)} entries")
    return max_error


def audit(work: Path, results: Path) -> dict:
    """只读复算 19 × 27 组计数、三轮等权均值和样本标准差。差异直接报错。"""
    protocol = (work / "protocol.json").read_bytes()
    arms, cuts = _grid(json.loads(protocol)["arms"])
    counts = _counts(work, cuts, _CLIPS)
    rounds, summary = _metrics(counts, arms)
    data = (results / "rounds.csv").read_bytes()
    means = (results / "summary.csv").read_bytes()
    return dict(
        verified=True,
        clips=_CLIPS,
        versions=len(_CASES),
        arms=len(arms),
        domain_per_version=counts[0],
        targets=counts[1].tolist(),
        rounds_checked=len(rounds),
        summary_checked=len(summary),
        max_round_error=_compare(data, rounds, rounds=True),
        max_summary_error=_compare(means, summary, rounds=False),
        abs_tol=_TOL,
        protocol_sha256=hashlib.sha256(protocol).hexdigest(),
        rounds_sha256=hashlib.sha256(data).hexdigest(),
        summary_sha256=hashlib.sha256(means).hexdigest(),
    )
