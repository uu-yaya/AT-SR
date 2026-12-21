"""逐点验封和 P0 评价登记。只检查已有轨迹，不调用缺失恢复和写回入口。"""

from math import fsum
from types import SimpleNamespace
import numpy as np
from utils.io import need, sha
from utils.readers.anatomy import COCO, torso_scales
from ..inputs import pad as registration, reconstruction
from ..inputs.ofmr_source import registered
from ..inputs.acceptance import compare
from ..predict.ofmr import endpoints
from ..predict.sor import full_alarm
from .pad import truth_arrays
from . import ofmr_c14


def equal(name, x, y):
    need(x.shape == y.shape and x.dtype == y.dtype, f"Invalid {name} layout")
    if not np.array_equal(x, y, equal_nan=True):
        idx = np.argwhere(~((x == y) | (np.isnan(x) & np.isnan(y))))
        raise ValueError(f"{name} differs at {len(idx)} indices {idx.tolist()}")


PAIR_FIELDS = ("endpoints", "weights", "write", "post_valid", "M_remain")


def differences(a, b):
    diff = {}
    for k in PAIR_FIELDS:
        need(a[k].shape == b[k].shape, f"Different {k} layout")
        if not np.array_equal(a[k], b[k]):
            diff[k] = np.argwhere(a[k] != b[k]).tolist()
    return diff


def validate(z, y, take, method, r):
    """用原观测核对端点。在保存的读数上核查单侧复制及双侧斜率恒等式。"""
    loc, side, weights, gap = endpoints(z)
    t, p, j = loc
    left, right = side.T
    alarm = full_alarm(z)
    need(
        r["scheme"].item() == method and method in ("M-A", "M-B"),
        "Wrong recovery method",
    )
    need(
        not (take & ~alarm).any()
        and np.array_equal(y[~take], z["raw"][~take], equal_nan=True),
        "Wrong Xoff",
    )
    fields = dict(
        idx=np.column_stack((np.zeros_like(t), t, p, j)).astype(np.int16),
        gap=gap,
        endpoints=side,
        weights=weights,
        gap_kind=z["gap_kind"][loc],
        filled=z["filled"][loc],
        temporary=z["temporary"][loc],
    )
    for name in ("left", "right"):
        fields[name] = fields["original_" + name] = z[name + "_frame"][loc]
    pos, col = np.nonzero(side >= 0)
    origin = side[pos, col], p[pos], j[pos]
    values = np.full((*side.shape, 2), np.nan)
    values[pos, col] = (z["raw"] if method == "M-A" else y)[origin]
    fields["endpoint_xy"] = values
    for name, mask in (("endpoint_alarm", alarm), ("endpoint_accepted", take)):
        flags = np.zeros_like(side, dtype=bool)
        flags[pos, col] = mask[origin]
        fields[name] = flags
    for k, value in fields.items():
        equal(k, r[k], value)

    # 无效整轨迹优先于无端点。冻结入口在读取方案端点之前先检查原始临时坐标。
    both = (left >= 0) & (right >= 0)
    check = np.where((left >= 0)[:, None], values[:, 0], values[:, 1])
    with np.errstate(invalid="ignore", over="ignore"):
        step = (values[both, 1] - values[both, 0]) / (right[both] - left[both])[:, None]
        check[both] += step * (t[both] - left[both])[:, None]
    reason = np.zeros(len(t), np.uint8)
    reason[(left < 0) & (right < 0)] = 1
    reason[~np.isfinite(z["raw"]).all(axis=(0, 3))[p, j]] = 3
    reason[
        (reason == 0)
        & ~(np.isfinite(check) & np.isfinite(fields["temporary"])).all(axis=1)
    ] = 4
    written = reason == 0
    write = np.zeros_like(z["observed"])
    write[loc] = written
    terminal = dict(
        write=write,
        written=written,
        reason=reason,
        post_valid=z["observed"] | write,
        M_remain=z["explicit_missing"] & ~write,
    )
    for k, value in terminal.items():
        equal(k, r[k], value)
    need(
        r.keys() == fields.keys() | terminal.keys() | {"coordinates", "scheme"}
        and r["coordinates"].shape == y.shape
        and r["scheme"].shape == (),
        "Incomplete recovery output",
    )
    equal("retained Xoff", r["coordinates"][~write], y[~write])
    equal("written coordinates", r["coordinates"][write], check[written])


def evaluation(src, cfg, rec, selected):
    for info, truth, scales, ordered, _, _ in review_rows(src, cfg, rec, selected):
        yield info, truth, scales, ordered


def review_rows(src, cfg, rec, selected):
    """须在公开结果全数验封后调用。确认评价位置与实际登记清单及参考尺度同源。"""
    with registered(cfg, src["plan"]["requests"]) as (
        root,
        batch,
        rows,
        originals,
        sparse,
    ):
        compare("batch", batch, src["batch"])
        expected = {
            m["token"]: {k: v for k, v in m.items() if k != "prior"}
            for m in src["members"]
        }
        seen: set[str] = set()
        for row in rows:
            token = registration.token(row)
            if token not in selected:
                continue
            rec["current"] = token
            raw = originals[row["source_id"]]
            info = registration.member(row, raw)
            compare("registered member", info, expected[token])
            need(token not in seen, "Duplicate evaluation member")
            seen.add(token)
            truth = truth_arrays(root, row)
            obs = truth["reference_observed"]
            off, miss = truth["offset"], truth["missing"]
            need(
                not ((miss & off) | ((miss | off) & ~obs)).any(),
                "Invalid artificial positions",
            )
            # 从同一登记快照取得位置、轮次、部位与原始尺度。不能只比新增点总数。
            mask = None
            if row.get("miss_id"):
                mask = sparse["miss_id"][row["miss_id"]]
                compare("missing record", mask["miss_id"], row["miss_id"])
                restored = reconstruction.restore_mask(
                    SimpleNamespace(observed=obs),
                    row,
                    mask,
                    reconstruction.MISSING[row["condition"]],
                )
                need(np.array_equal(restored, miss), "Mismatched artificial positions")
                if row["condition"] == "C14":
                    if "mask_check" not in rec:
                        rec["mask_check"] = sha(ofmr_c14.__file__)
                    ofmr_c14.check_mask(obs, miss, mask)
            else:
                need(row["condition"] == "C0" and not miss.any(), "Missing mask record")
            ordered: list = []
            if row.get("off_id"):
                offset = sparse["off_id"][row["off_id"]]
                reconstruction.bound(offset, row)
                compare("offset record", offset["off_id"], row["off_id"])
                ordered = offset["points"]
            compare(
                "off_id",
                sorted(ordered),
                sorted([[p, j, t] for t, p, j in np.argwhere(off).tolist()]),
            )
            scales, _ = torso_scales(truth["reference"], obs, COCO)
            people = np.nonzero(off)[1]
            need(
                np.all(scales[people] >= 5) and np.isfinite(scales[people]).all(),
                "Review P0 offset eligibility",
            )
            compare(
                "P0 offset scales",
                scales[people].tolist(),
                [raw["scales"][p] for p in people],
            )
            yield info, truth, scales, ordered, raw, mask
        need(seen == set(selected), "Incomplete evaluation")
        rec.pop("current")


def measures(r, truth, scales):
    miss, off = truth["missing"], truth["offset"]
    untouched = truth["reference_observed"] & ~miss & ~off
    y = r["coordinates"]
    ref = truth["reference"]
    modified = np.linalg.norm(y[untouched] - ref[untouched], axis=1) > 1e-6
    errors = np.linalg.norm(y[off] - ref[off], axis=1) / scales[np.nonzero(off)[1]]
    need(np.isfinite(errors).all(), "Invalid NMEoff")
    recovered = r["write"] & miss
    remain = r["M_remain"] & miss
    need(
        np.array_equal(miss, recovered | remain) and not (recovered & remain).any(),
        "Artificial partition mismatch",
    )
    return totals(
        [
            dict(
                missing=int(miss.sum()),
                filled=int(recovered.sum()),
                remaining=int(remain.sum()),
                untouched=int(untouched.sum()),
                modified=int(modified.sum()),
                offsets=len(errors),
                error_sum=fsum(errors),
            )
        ]
    )


def totals(items):
    counts = {
        k: sum(r[k] for r in items)
        for k in ("missing", "filled", "remaining", "untouched", "modified", "offsets")
    }
    counts["error_sum"] = fsum(r["error_sum"] for r in items)
    for metric, num, den in (
        ("gfr", "filled", "missing"),
        ("umr", "modified", "untouched"),
        ("nmeoff", "error_sum", "offsets"),
    ):
        counts[metric] = counts[num] / counts[den] if counts[den] else None
    counts["undefined"] = {
        k: "zero_denominator" for k, v in counts.items() if v is None
    }
    if not counts["filled"]:
        counts["undefined"]["nme_fill"] = "no_recovered_artificial_position"
    return counts
