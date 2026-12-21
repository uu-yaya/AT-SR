"""2.3 C 的逐轮期望、共同评价集合与精确方向。保留有理数至汇总结束。"""

from fractions import Fraction
from math import isfinite
from utils.io import need
from .sor_offsets import direction

METHODS = ("random", "topk", "full")
CONTROLS = METHODS[:2]
RATES = {"retention_pp": "retention_pct", "rejection_pp": "rejection_pct"}


def expectation(n, k, fixed, all_write):
    """仅在相同分母下对加性分子求期望。N=0 时没有随机部分。"""
    need(
        0 <= k <= n and fixed.keys() == all_write.keys(),
        "Invalid matched budget or fields",
    )
    if not n:
        need(fixed == all_write, "Inconsistent fixed writes at N=0")
        return fixed.copy()
    p = Fraction(k, n)
    # 固定项与全写项包含同一批未写回的偏移。按权重相加避免相减消去。
    return {key: (1 - p) * v + p * all_write[key] for key, v in fixed.items()}


def quality(n, k, B, H, observed):
    """B、H 均取整个有证据可评价偏移集合。未扰动点等其余成员也参与选择。"""
    need(
        0 <= k <= n
        and B >= 0
        and H >= 0
        and B + H <= n
        and set(observed) == {"topk", "full"},
        "Invalid quality population",
    )
    for b, r in observed.values():
        need(
            0 <= b <= B and 0 <= r <= H and 0 <= k - (b + H - r) <= n - B - H,
            "Incompatible decisions on beneficial and harmful candidates",
        )
    random = (Fraction(k * B, n), Fraction((n - k) * H, n)) if n else (0, 0)
    result = {}
    for name, (b, r) in dict(random=random, **observed).items():
        result[name] = dict(
            b=b,
            r=r,
            retention_pct=Fraction(100 * b, B) if B else None,
            rejection_pct=Fraction(100 * r, H) if H else None,
        )
    return result


def difference(a, b):
    need((a is None) == (b is None), "Inconsistent denominators")
    return None if a is None else a - b


def deltas(row, control):
    m = row["methods"]
    return {
        key: difference(m["full"][rate], m[control][rate])
        for key, rate in RATES.items()
    }


def trend(rows, get):
    def value(row):
        # 整数计数及差值在求均值前转分数，避免非整均值先被转成浮点数。
        x = get(row)
        return Fraction(x) if isinstance(x, int) else x

    result = direction(rows, value)
    avg = result["mean"]
    result["mean_exact"] = str(avg) if isinstance(avg, (Fraction, int)) else None
    result["direction"] = None if avg is None else (avg > 0) - (avg < 0)
    return result


def judgment(rows, control):
    """描述统计的轮次由原表决定。单项和联合判断仅在各自可判断轮上重新计算。"""
    values = [
        dict(draw=r["draw"], **deltas(r, control)) for r in rows if r["selection"]
    ]
    common = [v for v in values if all(v[k] is not None for k in RATES)]

    def describe(data):
        return {key: trend(data, lambda v: v[key]) for key in RATES}

    joint = describe(common)
    positive = [v["draw"] for v in common if all(v[k] > 0 for k in RATES)]
    joint.update(
        n=len(common),
        draws=[v["draw"] for v in common],
        both_positive=len(positive),
        both_positive_draws=positive,
        status="multiple"
        if len(common) > 1
        else "single"
        if common
        else "no_common_draw",
        both_means_higher=all(joint[k]["mean"] > 0 for k in RATES)
        if len(common) >= 2
        else None,
    )
    return dict(single=describe(values), joint=joint)


def numeric(obj):
    """精确方向和轮均值均已计算完毕，最后转为 JSON 数值。"""
    if isinstance(obj, dict):
        return {k: numeric(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [numeric(v) for v in obj]
    if isinstance(obj, Fraction):
        return obj.numerator if obj.denominator == 1 else float(obj)
    if isinstance(obj, float):
        need(isfinite(obj), "Nonfinite matched statistic")
    return obj
