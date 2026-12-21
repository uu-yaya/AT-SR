"""C4 固定阈值下，邻帧按点去重，偏移点按相隔两帧分组。"""

from collections import defaultdict
from utils.io import need
import numpy as np
from .pad_metrics import series


def near(mask, d):
    result = np.zeros_like(mask)
    result[d:] = mask[:-d]
    result[:-d] |= mask[d:]
    return result


def clip(offset, background, can, off, on):
    need(
        all(
            v.shape == offset.shape and v.dtype == bool
            for v in (offset, background, can, off, on)
        )
        and not ((offset & background) | (on & ~off) | (off & ~can)).any(),
        "Invalid peak comparison",
    )
    close = near(offset, 2)
    neighbors = near(offset, 1) & can & background

    def counts(mask):
        return dict(
            N=int(mask.sum()),
            K=int((mask & off).sum()),
            D=int((mask & off & ~on).sum()),
        )

    def rows(mask, flags):
        loc = np.argwhere(mask)
        loc[:, 0] += 2
        return np.column_stack([loc, *(flag[mask] for flag in flags)]).tolist()

    return dict(
        apart2=counts(offset & close),
        isolated=counts(offset & ~close),
        offsets=rows(offset, [close, can, off, on]),
        neighbors=rows(neighbors, [off, on]),
    )


def ratio(n, d):
    return n / d if d else None


def subtract(a, b):
    return a - b if a is not None and b is not None else None


def summary(clips):
    def group(items):
        n, k, d = (sum(p[key] for p in items) for key in "NKD")
        need(0 <= d <= k <= n, "Invalid peak counts")
        return dict(
            N=n, K=k, D=d, loss_pp=ratio(100 * d, n), removed_pct=ratio(100 * d, k)
        )

    a, b = (group([c[k] for c in clips]) for k in ("apart2", "isolated"))
    total = group([a, b])
    need(sum(len(c["offsets"]) for c in clips) == total["N"], "Wrong offset membership")
    diff = {k: subtract(a[k], b[k]) for k in ("loss_pp", "removed_pct")}
    rows = [v for c in clips for v in c["neighbors"]]
    n = len(rows)
    off, on = (sum(x[i] for x in rows) for i in (3, 4))
    return dict(
        apart2=a,
        isolated=b,
        total=total,
        apart2_minus_isolated=diff,
        neighbors=dict(
            points=n,
            off=off,
            on=on,
            removed=off - on,
            off_rate=ratio(off, n),
            on_rate=ratio(on, n),
            delta_pp=ratio(100 * (off - on), n),
        ),
    )


def export(members):
    by_draw = defaultdict(list)
    for m in members:
        need(m["condition"] == "C4", "Peak cost requires only C4")
        by_draw[m["draw"]].append(m["detail"])
    rounds = [dict(draw=d, **summary(clips)) for d, clips in sorted(by_draw.items())]
    summary_fields: dict[str, tuple[str, ...]] = {
        k: ("loss_pp", "removed_pct")
        for k in ("total", "apart2", "isolated", "apart2_minus_isolated")
    }
    summary_fields["neighbors"] = ("off_rate", "on_rate", "delta_pp")
    return dict(
        rounds=rounds,
        columns=dict(
            offsets=["frame", "slot", "joint", "apart2", "can", "off", "on"],
            neighbors=["frame", "slot", "joint", "off", "on"],
        ),
        table_C={
            k: {field: series([r[k][field] for r in rounds]) for field in fields}
            for k, fields in summary_fields.items()
        },
    )
