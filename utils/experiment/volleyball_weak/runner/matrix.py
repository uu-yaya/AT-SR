"""WS-41 的识别输入、配对方向以及各方法共用的可观测输入。"""

from functools import lru_cache

import yaml

from atsr.pipeline import _config
from mpgcn.dataset.atsr_feeders.volleyball_weak import apply_rmfm, build_features
from utils.io import need
from ..archive import EXPERIMENT
from ..roster import roster
from . import perturb, repair

SPEC = EXPERIMENT / "readiness/protocol.yaml"
REMOVALS = {
    "w/o ITRC": ("C5", "C6"),
    "w/o SCG": ("C4", "C5", "C6"),
    "w/o OFMR": ("C5", "C6", "WS-S2"),
    "w/o RMFM": ("C14",),
}
LOCAL_ONLY = {f"C{i}" for i in range(8, 13)}
CONDITIONS = ({"C0"} | set(perturb.CONDITIONS)) - LOCAL_ONLY


def load():
    spec = yaml.safe_load(SPEC.read_bytes())
    need(
        spec["mode"] == "Verify"
        and spec["dataset"] == "volleyball-weak"
        and spec["frames"] == 41
        and spec["classes"] == 8
        and spec["split"] == perturb.DATA
        and tuple(spec["seeds"]) == perturb.SEEDS
        and spec["detection"] == repair.THRESHOLDS
        and spec["target_alpha"] == 0.004
        and spec["max_span"] == _config()["offset"]["max_span"] == 6
        and spec["scg"] == _config()["gate"]["threshold"] == 0.18359375
        and spec["no_evidence"] == _config()["gate"]["no_virtual"] == "F1"
        and spec["bootstrap_draws"] == 10000
        and spec["bootstrap_unit"] == "video"
        and spec["bootstrap_seed"] == 20261226
        and spec["paired_rounds"] is True
        and set(spec["local_only"]) == LOCAL_ONLY
        and spec["part_frames"]
        == {"C2": 5, "C6": 5, "WS-S1": 10, "WS-S2": 10, "C14": 41}
        and spec["components"] == ["MedSub", "ScaleNorm", "PeakFilter"]
        and spec["component_conditions"] == ["C0", "C3", "C4", "C5", "C6"],
        "WS-41 protocol and adapter mismatch",
    )
    methods = spec["recognition"]
    need(set(methods) == CONDITIONS, "Missing or extra WS-41 conditions")
    plan, pairs = [], []
    for c, group in methods.items():
        required = set()

        def compare(a, b):
            pairs.append((c, a, b))
            required.update((a, b))

        if c != "C14":
            direct = "Clean-Ref" if c == "C0" else "Unrepaired"
            for arm in repair.THRESHOLDS:
                compare(direct, "AT-SR-" + arm)
                if c in ("C0", "C5", "C6", "WS-S2"):
                    compare("Naive-Rep-" + arm, "AT-SR-" + arm)
            compare("AT-SR-V", "AT-SR-R")
            compare("AT-SR-R", "AT-SR-W")
            compare("AT-SR-V", "AT-SR-W")
            if c == "C0":
                compare(direct, "Naive-Rep-W")
                compare(direct, "Miss-Only")
                compare("Miss-Only", "AT-SR-W")
            else:
                # 每个片段的原始预测只在 C0 生成一次。
                pairs.extend([(c, "Clean-Ref", direct), (c, "Clean-Ref", "AT-SR-W")])
            if c in ("C1", "C2", "WS-S1"):
                compare("Mask-Only", "AT-SR-W")
            if c in ("C5", "C6", "C7", "WS-S2"):
                compare("Miss-Only", "AT-SR-W")
        for removal, when in REMOVALS.items():
            if c in when:
                compare(removal, "AT-SR-W")
        need(
            set(group) == required and len(group) == len(required), f"Invalid group {c}"
        )
        plan.extend(
            (c, d, m) for d in ((0,) if c == "C0" else (1, 2, 3)) for m in group
        )
    need(
        len(plan) == len(set(plan)) == 218 and len(pairs) == len(set(pairs)) == 125,
        "Missing or duplicated WS-41 comparison",
    )
    return spec, tuple(plan), tuple(pairs)


def provider(reader, split):
    """先核对分区和版本，再读片段。共享同一原始槽位、球轨迹、掩码与偏移。"""
    need(split in ("validation", "test"), "Unexpected inference partition")
    samples = frozenset(roster()[split])
    supported = frozenset(load()[1])
    native = lru_cache(16)(reader)

    @lru_cache(48)
    def plan(sample, d):
        xy, _ = native(sample)
        return perturb.prepare(xy, split=split, sample_id=sample, draw=d)

    @lru_cache(16)
    def residual(sample, d):
        _, ball = native(sample)
        state = repair.repair(plan(sample, d).observable("C14"))
        before = build_features(state["coordinates"], ball)
        after = apply_rmfm(before.copy(), state["M_remain"])
        before.flags.writeable = after.flags.writeable = False
        return before, after

    def make(sample, c, d, method):
        need(
            sample in samples and type(d) is int and (c, d, method) in supported,
            "Unknown WS-41 clip, draw or method",
        )
        if c == "C14":
            return residual(sample, d)[int(method == "AT-SR-W")]
        xy, ball = native(sample)
        raw = xy if c == "C0" else plan(sample, d).observable(c)
        return repair.features(raw, ball, method)

    return make
