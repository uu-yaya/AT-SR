"""D4(a) 逐点保留首次未通过环节，所有比例以该轮全部人工偏移为分母。"""

from fractions import Fraction
from math import isfinite
from utils.io import need
from ..inputs.offset_inputs import AMPLITUDES
from .pad_metrics import series

STATES = ["undecidable", "nonpeak", "below_or_equal", "hit"]


def classify(score, can, peak, gate):
    need(not peak or can, "Peak outside eligible centres")
    if not can:
        return 0, False
    need(score is not None and isfinite(score), "Missing eligible score")
    above = score > gate
    return (2 + int(above), False) if peak else (1, above)


def population(states, hits):
    counts = [0] * 4
    loss = 0
    for code, strict in states:
        counts[code] += 1
        loss += int(strict)
    n = sum(counts)
    need(counts[-1] == hits and loss <= counts[1], "Table 40 differs from Rec")
    rates = [x / n if n else None for x in counts]
    return dict(total=n, counts=counts, rates=rates, rec=rates[-1], above_nonpeak=loss)


def percentages(row):
    return [
        Fraction(100 * k, row["total"]) if row["total"] else None for k in row["counts"]
    ]


def interval(a, b, rounds):
    deltas = []
    for x, y in zip(rounds[a], rounds[b], strict=True):
        need(
            x["total"] == y["total"] or not min(x["total"], y["total"]),
            "Different offset denominators",
        )
        deltas.append(
            [
                v - u if u is not None and v is not None else None
                for u, v in zip(percentages(x), percentages(y), strict=True)
            ]
        )
    return dict(
        previous=a,
        following=b,
        draws_pp=[[float(v) if v is not None else None for v in row] for row in deltas],
        summary_pp=[series(v) for v in zip(*deltas, strict=True)],
    )


def curves(levels, rounds):
    figure = [
        dict(
            condition=c,
            multiplier=AMPLITUDES[c],
            summary_pct=[
                series(v)
                for v in zip(*(percentages(row) for row in rounds[c]), strict=True)
            ],
        )
        for c in levels
    ]
    partial = levels == ["C3", "C4"]
    return dict(
        states=STATES,
        rounds=rounds,
        figure=figure,
        partial=partial,
        increments=[]
        if partial
        else [interval(a, b, rounds) for a, b in zip(levels, levels[1:])],
        validation_difference=interval("C3", "C4", rounds) if partial else None,
    )
