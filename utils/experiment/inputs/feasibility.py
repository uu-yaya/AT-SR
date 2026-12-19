"""只按训练原始候选和正权重关节检查必要条件，不生成缺失掩码。"""

from .population import offset_plan
from .selection import segment_bounds


def inspect_clip(sample, video, eligible, positive):
    plan = offset_plan(eligible, eligible)
    retained = eligible[:, :, list(positive)].transpose(1, 2, 0)
    upper = segment_bounds(retained)["upper"]
    shortage = max(0, plan["N"] - upper)
    return dict(
        sample=sample,
        video=video,
        e=plan["e"],
        N=plan["N"],
        positive=int(retained.sum()),
        upper=upper,
        shortage=shortage,
        state="zero_plan"
        if not plan["N"]
        else "impossible"
        if shortage
        else "not_ruled_out",
    )


def summarize(clips, levels):
    cache: dict = {}
    result = []
    for level in levels:
        weights = level["weights"]
        if weights is None:
            result.append(
                dict(
                    level=level["level"], state="not_applicable", reason=level["reason"]
                )
            )
            continue
        positive = tuple(i for i, w in enumerate(weights) if w > 0)
        if positive not in cache:
            cache[positive] = [
                inspect_clip(sample, video, eligible, positive)
                for sample, video, eligible in clips
            ]
        details = cache[positive]
        denominator = sum(r["N"] > 0 for r in details)
        bad = [r for r in details if r["shortage"]]
        peak = max((r["shortage"] for r in bad), default=0)
        affected = sorted({r["video"] for r in bad})
        result.append(
            dict(
                level=level["level"],
                state="checked",
                positive_joints=list(positive),
                joint_count=len(positive),
                positive_plans=denominator,
                zero_plans=len(clips) - denominator,
                impossible=len(bad),
                rate=len(bad) / denominator if denominator else None,
                videos=affected,
                video_count=len(affected),
                max_shortage=peak,
                worst=[r["sample"] for r in bad if r["shortage"] == peak],
                details=details,
            )
        )
    return result


def choice(level, names):
    from .build import fingerprint

    values = {
        key: level[key]
        for key in ("level", "threshold", "counts", "exceed", "frequencies", "weights")
    }
    values.update(joints=list(names), estimate="full_train")
    return dict(**values, weights_id=fingerprint(values))
