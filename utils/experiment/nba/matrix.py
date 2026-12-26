"""NBA 识别矩阵和按片段共用的输入。生成与处理分离，修复端只接收观测。"""

from functools import lru_cache
from pathlib import Path

import yaml

from atsr.pipeline import _config
from mpgcn.dataset.atsr_feeders.nba import build_features, nba_graph
from mpgcn.dataset.atsr_feeders.nba_rmfm import mask_residual_features
from utils.io import need
from . import c14, perturb, repair

SPEC = Path(__file__).resolve().parents[3] / "experiments/nba/experiment.yaml"
REMOVALS = {
    "w/o ITRC": ("C5", "C6"),
    "w/o SCG": ("C4", "C5", "C6"),
    "w/o OFMR": ("C5", "C6"),
    "w/o RMFM": ("C14",),
}
CONDITIONS = {f"C{i}" for i in range(8)} | {"C13", "C14", "NBA-VB", "NBA-S1", "NBA-S2"}


def load():
    spec = yaml.safe_load(SPEC.read_text())
    need(
        spec["mode"] == "Frozen"
        and spec["dataset"] == "nba"
        and spec["frames"] == 72
        and spec["protocol"] == perturb.PROTOCOL == c14.VERSION
        and spec["split"] == perturb.DATA
        and spec["visibility"] == "B"
        and tuple(spec["seeds"]) == perturb.SEEDS == c14.SEEDS
        and spec["target_alpha"] == 0.019
        and spec["detection"] == repair.THRESHOLDS
        and spec["max_span"] == _config()["offset"]["max_span"] == 6
        and spec["scg"] == _config()["gate"]["threshold"] == 0.18359375
        and spec["bootstrap_draws"] == 10000
        and spec["bootstrap_seed"] == 20261226,
        "Protocol and adapter mismatch",
    )
    methods = spec["recognition"]
    need(set(methods) == CONDITIONS, "Missing or extra NBA conditions")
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
                if c in ("C0", "C5", "C6", "NBA-S2"):
                    compare("Naive-Rep-" + arm, "AT-SR-" + arm)
            compare("AT-SR-V", "AT-SR-R")
            compare("AT-SR-R", "AT-SR-N")
            compare("AT-SR-V", "AT-SR-N")
            if c == "C0":
                compare(direct, "Naive-Rep-N")
            else:
                pairs.extend([(c, "Clean-Ref", direct), (c, "Clean-Ref", "AT-SR-N")])
            if c in ("C1", "C2", "NBA-S1"):
                compare("Mask-Only", "AT-SR-N")
            if c in ("C5", "C6", "C7", "NBA-S2"):
                compare("Miss-Only", "AT-SR-N")
        for removal, when in REMOVALS.items():
            if c in when:
                compare(removal, "AT-SR-N")
        need(
            set(group) == required and len(group) == len(required),
            f"Invalid methods in {c}",
        )
        plan.extend(
            (c, d, m) for d in ((0,) if c == "C0" else (1, 2, 3)) for m in group
        )
    need(len(pairs) == len(set(pairs)), "Duplicate comparison")
    return spec, tuple(plan), tuple(pairs)


def provider(reader, split):
    """按批缓存相同输入。C14 两方案使用同一份上游输出，区别仅为 RMFM。"""
    need(split in ("validation", "test"), "Expected validation or test")
    native = lru_cache(16)(reader)

    @lru_cache(48)
    def plan(sample, d):
        x, v, _ = native(sample)
        return perturb.prepare(x, v, split=split, sample_id=sample, draw=d)

    @lru_cache(16)
    def data(sample, c, d):
        x, v, obj = native(sample)
        if c == "C0":
            need(d == 0, "Clean draw")
            return x, v, obj
        y, w = plan(sample, d).observable(c)
        return y, w, obj

    @lru_cache(16)
    def masked(sample, d):
        x, v, obj = native(sample)
        y, w, _, _ = c14.prepare(x, v, split=split, sample_id=sample, draw=d)
        state = repair.repair(y, w)
        pre = build_features(state["coordinates"], state["visible"], obj)
        g = nba_graph()
        post = mask_residual_features(
            pre.copy(), state["M_remain"], g.center, g.connect_joint
        )
        pre.flags.writeable = post.flags.writeable = False
        return pre, post

    def make(sample, c, d, method):
        if c == "C14":
            need(method in ("w/o RMFM", "AT-SR-N"), "Unsupported C14 method")
            return masked(sample, d)[int(method == "AT-SR-N")]
        return repair.features(*data(sample, c, d), method)

    return make
