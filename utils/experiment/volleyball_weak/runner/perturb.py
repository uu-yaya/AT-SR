"""WS-41 配对扰动。单片段、单轮、原槽位的二维坐标，准备端单独持有清单。"""

from functools import lru_cache, cached_property
import re

import numpy as np

from utils.experiment.inputs import manifests, selection
from utils.experiment.inputs.build import fingerprint
from utils.experiment.inputs.offset_inputs import AMPLITUDES
from utils.experiment.inputs.population import population, offset_plan
from utils.experiment.inputs.streams import domain_words, research_stream
from utils.experiment.inputs.whole_window import LIMIT, Exhausted
from utils.experiment.nba.perturb import Offsets, _angles
from utils.io import need, observed, read, sha
from utils.readers.anatomy import COCO
from ..archive import EXPERIMENT

PROTOCOL = "atsr.ws41.pad.validation.v1"
DATA = "volleyball-weak-native41-v1"
SEEDS = (656422696, 1670989958, 1479325634)
POLICY = EXPERIMENT / "results/ws-sampling-20261226/policy.json"
POLICY_SHA = "816a1b14c8deceaa4593bb8df0b92f04297f43bc371630f4e4b61726c0e6c29b"
CONDITIONS = tuple(f"C{i}" for i in range(1, 15)) + ("WS-FS", "WS-S1", "WS-S2")
FACTORS = {**AMPLITUDES, "WS-FS": 2.0, "WS-S2": 2.0}
MASKS = {
    "C1": "rand",
    "C2": "part",
    "C5": "rand",
    "C6": "part",
    "C7": "rand",
    "WS-S1": "long",
    "WS-S2": "long",
}
SPECIAL = {"C13": "position_uniform", "WS-FS": "fs_p999", "WS-S2": "long"}
# 主组和均匀组沿用 WS-3 的 purpose。另两组只附加各自的协议后缀。
SUFFIX = {
    "ws_p999": "",
    "position_uniform": "",
    "fs_p999": "/fs-transfer",
    "long": "/part-10f",
}


@lru_cache(maxsize=1)
def _weights():
    need(sha(POLICY) == POLICY_SHA, "Changed WS-41 sampling policy")
    policy = read(POLICY)
    need(
        policy["joints"] == list(COCO)
        and policy["selected_quantile"] == "P99.9"
        and policy["target"] == "WS-41",
        "Unexpected joint sampling policy",
    )
    return {k: tuple(policy["arms"][k]["weights"]) for k in ("ws_p999", "fs_p999")}


def _part(plan, duration):
    key = dict(plan.key, purpose=f"Part-{duration}f")
    mask = np.zeros_like(plan.observed)
    slots = np.flatnonzero(plan.occupied).tolist()
    areas = []
    if slots:
        order = research_stream(plan.seed, key).choice(
            len(slots) * 5, len(slots), replace=False
        )
        for index in order:
            part, i = divmod(int(index), len(slots))
            m = slots[i]
            start = int(
                research_stream(plan.seed, key, position=[m, part]).integers(
                    42 - duration
                )
            )
            region = (slice(start, start + duration), m, manifests.PART_JOINTS[part])
            mask[region] = plan.observed[region]
            areas.append((m, part, start))
    return mask, np.asarray(areas, np.int16).reshape(-1, 3)


def _whole(plan):
    """Part-41f 沿用 WS-6 的随机域与精简清单。抽空非空槽位时整组重抽。"""
    key = dict(plan.key, purpose="Part-41f", seed=plan.seed)
    slots = np.flatnonzero(plan.occupied).tolist()
    pool = [(m, part) for part in range(5) for m in slots]
    mask = np.zeros_like(plan.observed)
    attempts = []
    regions = []
    if slots:
        for attempt in range(1, LIMIT + 1):
            domain = [
                key["protocol"],
                key["data"],
                key["split"],
                key["video"],
                key["anchor"],
                key["draw"],
                key["purpose"],
                attempt,
                None,
            ]
            seed = np.random.SeedSequence([plan.seed, *domain_words(domain)])
            order = np.random.Generator(np.random.PCG64(seed)).choice(
                len(pool), len(slots), replace=False
            )
            mask.fill(False)
            regions = []
            for index in order:
                m, p = pool[index]
                region = (slice(None), m, manifests.PART_JOINTS[p])
                mask[region] = plan.observed[region]
                regions.append(
                    dict(
                        slot=m,
                        part=manifests.PART_NAMES[p],
                        start=0,
                        length=41,
                        added=int(mask[region].sum()),
                    )
                )
            lost = np.flatnonzero(
                plan.occupied & ~(plan.observed & ~mask).any((0, 2))
            ).tolist()
            attempts.append(dict(attempt=attempt, lost=lost, regions=regions))
            if not lost:
                break
        else:
            raise Exhausted(attempts)
    record = dict(
        **key,
        slots=slots,
        observations=int(plan.observed.sum()),
        regions=regions,
        skipped=not slots,
        attempt_count=len(attempts),
        attempts=attempts,
        retries=max(0, len(attempts) - 1),
    )
    record["miss_id"] = fingerprint(
        dict(record, added=np.argwhere(mask.transpose(1, 2, 0)).tolist())
    )
    return mask, record


class Plan:
    def __init__(self, xy, *, split, sample_id, draw):
        need(
            split in ("train", "validation", "test")
            and isinstance(sample_id, str)
            and re.fullmatch(r"(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)", sample_id)
            and type(draw) is int
            and draw in (0, 1, 2, 3),
            "Invalid WS-41 version",
        )
        video, anchor = sample_id.split("-")
        self.key = dict(
            protocol=PROTOCOL,
            data=DATA,
            split=split,
            video=video,
            anchor=int(anchor),
            draw=draw,
        )
        self.name = sample_id
        xy = np.asarray(xy)
        need(
            xy.shape == (41, 12, 17, 2) and xy.dtype.kind in "fiu", "Expected WS-41 XY"
        )
        self.xy = np.array(xy, dtype=np.float64, order="C", copy=True)
        need(np.isfinite(self.xy).all(), "Nonfinite WS-41 coordinates")
        self.xy.flags.writeable = False
        self.observed = observed(self.xy)
        self.occupied = self.observed.any((0, 2))
        self.seed = SEEDS[draw - 1] if draw else None
        self._offsets = {}
        self.masks = {}
        self.regions = {}
        if draw:
            pop = population(self.xy, self.observed, COCO)
            self.eligible, self.scale = pop["E"], pop["scale"]
            self.plan = offset_plan(pop["H"], self.eligible)
            _, self.masks["rand"] = manifests.manifest(
                self, dict(self.key, purpose="Rand"), self.seed
            )
            for label, duration in (("part", 5), ("long", 10)):
                self.masks[label], self.regions[label] = _part(self, duration)

    @cached_property
    def whole(self):
        need(self.seed is not None, "C14 requires a numbered draw")
        return _whole(self)

    def offsets(self, arm="ws_p999"):
        need(self.seed is not None and arm in SUFFIX, "Expected a WS-41 offset arm")
        if arm not in self._offsets:
            key = dict(self.key, protocol=PROTOCOL + SUFFIX[arm])
            uniform = arm == "position_uniform"
            mode = "uniform" if uniform else "weighted"
            weights = (
                None
                if uniform
                else np.asarray(
                    _weights()["fs_p999" if arm == "fs_p999" else "ws_p999"]
                )
            )
            # 10 帧不参与主组的共同池。long 使用独立流且只排除 Rand 与 Part-10f。
            masks = [
                self.masks["rand"],
                self.masks["long" if arm == "long" else "part"],
            ]
            item = selection.select(
                self.eligible,
                masks,
                self.plan,
                dict(key, purpose=mode + "-points"),
                self.seed,
                weights,
            )
            need(
                item["state"] in ("selected", "skipped")
                and item["actual"] == self.plan["N"],
                f"WS-41 {self.key} {arm} {item['state']} shortage={item['shortage']}",
            )
            pts = np.asarray(item["points"], np.int16).reshape(-1, 3)
            angles, unit, retries = _angles(
                self.xy,
                self.scale,
                pts,
                dict(key, seed=self.seed, purpose=mode + "-directions"),
            )
            prob = item["attempts"][-1]["conditional"] if len(pts) else []
            self._offsets[arm] = Offsets(
                pts,
                angles,
                unit,
                np.asarray(prob),
                item["pool"],
                retries,
                item["attempts"][:-1],
            )
        return self._offsets[arm]

    def observable(self, condition):
        """只返回坐标副本，原始输入仅取 draw=0。"""
        need(
            (condition == "C0" if self.seed is None else condition in CONDITIONS),
            "Invalid WS-41 condition or draw",
        )
        result = self.xy.copy()
        if condition in FACTORS:
            off = self.offsets(SPECIAL.get(condition, "ws_p999"))
            t, m, j = off.index
            result[t, m, j] += (FACTORS[condition] * self.scale[m, None]) * off.unit
        if condition in MASKS:
            result[self.masks[MASKS[condition]]] = 0
        if condition == "C14":
            result[self.whole[0]] = 0
        return result


def prepare(xy, *, split, sample_id, draw):
    """准备端按划分名册核对 sample_id；本函数不读样本、球轨迹或标签。"""
    return Plan(xy, split=split, sample_id=sample_id, draw=draw)
