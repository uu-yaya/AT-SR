"""表 30、表 C1 的输入端明细与图 16 的逐轮分布。无下游推理。"""

from math import fsum
from statistics import mean, stdev
import numpy as np

from utils.io import need
from .acceptance import compare
from .manifests import OFFSETS
from .selection import check_weights


def distribution(members, conditions, selections):
    """共同选点清单跨幅度只取一次。分组和期望成员由请求及原始名册决定。"""
    groups = {
        "uniform" if c == "C13" else "weighted" for c in conditions if c in OFFSETS
    }
    expected = {(*key, g, d) for key in members for g in groups for d in range(1, 4)}
    seen = set()
    counts = {(g, d): [0] * 17 for g in groups for d in range(1, 4)}
    weights = None
    for s in selections:
        key = tuple(s[k] for k in ("split", "video", "anchor", "group", "draw"))
        need(
            key in expected and key not in seen,
            f"Unexpected or duplicate selection {key}",
        )
        seen.add(key)
        g, d = key[-2:]
        n = len(s["points"])
        compare(f"{key} actual", s["actual"], n)
        compare(f"{key} plan", s["N"], n)
        compare(f"{key} state", s["state"], "selected" if n else "skipped")
        need(n or s["zero_reason"], f"Missing zero reason {key}")
        bins = [0] * 17
        for _, j, _ in s["points"]:
            need(type(j) is int and 0 <= j < len(bins), f"Invalid joint {j} at {key}")
            bins[j] += 1
            counts[g, d][j] += 1
        compare(f"{key} joint counts", s["selected_by_joint"], bins)
        if g == "weighted":
            identity = {k: s[k] for k in ("weight_version", "weight_sha256", "weights")}
            if weights is None:
                check_weights(
                    dict(version=s["weight_version"], weights=s["weights"]), len(bins)
                )
                weights = identity
            compare("weight identity", identity, weights)
    if missing := expected - seen:
        raise ValueError(f"Absent selection {min(missing)}")
    result = {}
    for g in sorted(groups):
        rounds: list[dict] = []
        for d in range(1, 4):
            bins = counts[g, d]
            n = sum(bins)
            p = [x / n for x in bins] if n else None
            item: dict = dict(
                draw=d,
                members=len(members),
                counts=bins,
                denominator=n,
                proportions=p,
                zero_reason=None if n else "no_selected_points",
            )
            if g == "weighted":
                assert weights is not None
                item["tvd"] = (
                    fsum(abs(a - b) for a, b in zip(p, weights["weights"], strict=True))
                    / 2
                    if p
                    else None
                )
            rounds.append(item)
        ratios = [r["proportions"] for r in rounds]
        complete = all(ratios)
        summary: dict = dict(
            rounds=rounds,
            mean_proportions=list(map(mean, zip(*ratios))) if complete else None,
        )
        if g == "weighted":
            assert weights is not None
            distances = [r["tvd"] for r in rounds]
            summary.update(
                weights,
                tvd_mean=mean(distances) if complete else None,
                tvd_sample_sd=stdev(distances) if complete else None,
            )
        else:
            summary.update(reference=1 / 17)
        result[g] = summary
    return result


def audit(originals, sparse):
    """原始片段及实际清单分别计数，按 ID 关联封存的有序明细。"""
    counts = [0, 0, 0]
    clips = {}
    for key, r in originals.items():
        frames, slots, joints = r["fields"]["observed"]["shape"]
        kinds = [0 if n == 0 else 2 if n == frames * joints else 1 for n in r["slots"]]
        for i in kinds:
            counts[i] += 1
        centers = {}
        for k, packed in r["members"].items():
            bits = np.unpackbits(
                np.frombuffer(bytes.fromhex(packed), dtype=np.uint8),
                bitorder="little",
                count=frames * slots * joints,
            )
            centers[k] = bits.reshape(frames, slots, joints).sum((0, 2)).tolist()
        clips[key] = dict(slot_classes=kinds, centers=centers)
    total = sum(counts)
    masks = {
        k: dict(
            purpose=m["purpose"],
            regions=m["regions"],
            added=len(m["added"]),
            retries=m["retries"],
            skipped=m["skipped"],
        )
        for k, m in sparse["miss_id"].items()
    }
    selections = {
        k: {
            field: s[field]
            for field in (
                "source_id",
                "group",
                "draw",
                "screening",
                "e",
                "N",
                "zero_reason",
                "actual",
                "selected_by_joint",
                "bounds",
                "available",
                "max_selected",
                "attempt_count",
                "retries",
                "shortage",
                "state",
            )
        }
        | {"pool_size": s["pool"]["size"]}
        for k, s in sparse["off_id"].items()
    }
    directions = {
        k: {field: d[field] for field in ("off_id", "attempts", "retries", "failed")}
        for k, d in sparse["direction_id"].items()
    }
    return dict(
        slots=dict(
            classes=["empty", "partial", "complete"],
            denominator=total,
            counts=counts,
            proportions=[x / total for x in counts],
        ),
        clips=clips,
        masks=masks,
        selections=selections,
        directions=directions,
    )
