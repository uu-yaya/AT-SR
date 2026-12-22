"""同一组抽样下独立累计逐片段判对差与逐视频判对数。"""

from fractions import Fraction
import numpy as np
import yaml

from utils.io import need
from ..pad_contract import ROOT, checked_bytes

CONFIG = "config/volleyball/recognition-bootstrap.yaml"
SHA = "9b58b2dc6b32f8302fbe9f5747f0213bd55568cfdf4b8d6a00b905de02063df7"


def check(indices, counts, columns, expected):
    """索引允许整行都是 0。视频重数还必须与同次原始抽样逐列相符。"""
    n = len(columns)
    need(
        n > 0
        and all(type(c) is int for c in columns)
        and all(type(c) is int for c in expected)
        and list(columns) == sorted(set(expected)),
        "Video order or membership changed",
    )
    for kind, x in (("indices", indices), ("multiplicities", counts)):
        need(
            isinstance(x, np.ndarray)
            and x.dtype.kind in "iu"
            and x.ndim == 2
            and x.shape[1] == n
            and len(x) > 0
            and (x >= 0).all()
            and (x <= (n - 1 if kind == "indices" else n)).all(),
            f"Invalid {kind}",
        )
    need(
        indices.shape == counts.shape and (counts.sum(axis=1) == n).all(),
        "Wrong number of video draws",
    )
    for col in range(n):
        need(
            np.array_equal(counts[:, col], (indices == col).sum(axis=1)),
            f"Frequency differs at video {columns[col]}",
        )


def sample(columns):
    cfg = yaml.safe_load(checked_bytes(ROOT / CONFIG, SHA))
    n = cfg["videos"]
    need(
        len(columns) == n
        and list(columns) == sorted(set(columns))
        and all(type(v) is int for v in columns),
        "Invalid synthetic video mapping",
    )
    generator = np.random.Generator(np.random.PCG64(cfg["seed"]))
    indices = generator.integers(n, size=(cfg["draws"], n), dtype=np.int64)
    counts = np.zeros_like(indices)
    np.add.at(counts, (np.arange(len(indices))[:, None], indices), 1)
    return cfg, indices, counts


def both(a, b, videos, indices, counts, columns):
    """输入为 [片段, 比较, 轮] 的两套判对指示，输出差值为百分点。"""
    need(
        a.shape == b.shape
        and a.ndim == 3
        and len(a) == len(videos)
        and a.shape[2] == 3
        and a.dtype == b.dtype == np.bool_,
        "Unpaired correctness masks",
    )
    check(indices, counts, columns, videos)
    clips = [np.flatnonzero(np.asarray(videos) == v) for v in columns]
    # 第一条路径保留重复抽中的全部片段，先逐片段作差。
    delta = b.astype(np.int8) - a.astype(np.int8)
    expanded = np.empty((len(indices), *a.shape[1:]), dtype=np.int64)
    sizes = np.empty(len(indices), dtype=np.int64)
    for i, row in enumerate(indices):
        members = np.concatenate([clips[j] for j in row])
        sizes[i] = len(members)
        expanded[i] = delta[members].sum(axis=0, dtype=np.int64)

    # 第二条路径仅对原始视频分别计数，先取两侧判对数再作差。
    weight = counts.astype(np.int64)
    video_sizes = np.array([len(c) for c in clips])
    left = np.stack([a[c].sum(axis=0) for c in clips])
    right = np.stack([b[c].sum(axis=0) for c in clips])
    n = weight @ video_sizes
    nets = np.tensordot(weight, right - left, axes=1)
    need(
        np.array_equal(n, sizes) and np.array_equal(nets, expanded),
        "Replayed round counts differ",
    )
    # 三轮分母相同，整数相加后才转百分点，零差不会因逐轮除法漂移。
    totals = expanded.sum(axis=2)
    independent_totals = weight @ (right - left).sum(axis=2)
    need(np.array_equal(totals, independent_totals), "Net counts differ")
    return dict(
        sample_size=n,
        video_size=video_sizes,
        a_correct=left,
        b_correct=right,
        round_net=nets,
        clip_net=totals,
        weighted_net=independent_totals,
        difference_pp=totals * 100 / (3 * sizes[:, None]),
    )


def ratios(net, den):
    need(
        net.shape == den.shape == (10000,)
        and np.all(den > 0)
        and net.dtype.kind in "iu"
        and den.dtype.kind in "iu",
        "Invalid exact endpoints source",
    )
    return [Fraction(100 * int(a), int(b)) for a, b in zip(net, den, strict=True)]


def endpoints(net, den):
    """线性分位数 (n−1)p 的有理数插值。"""
    values = sorted(ratios(net, den))

    def at(p):
        j, r = divmod((len(values) - 1) * p, 40)
        return ((40 - r) * values[j] + r * values[j + 1]) / 40

    return at(1), at(39)


def independent(net, den):
    """独立排列重数法结果。用精确分数检查排序，直接核对两个位置的权重。"""
    values = ratios(net, den)
    order = np.argsort(np.array(values, dtype=object), kind="stable")
    low, high = [(values[order[j]], values[order[j + 1]]) for j in (249, 9749)]
    return (low[0] + 39 * low[1]) / 40, (39 * high[0] + high[1]) / 40


def direction(lower, upper):
    return "increase" if lower > 0 else "decrease" if upper < 0 else "includes_zero"
