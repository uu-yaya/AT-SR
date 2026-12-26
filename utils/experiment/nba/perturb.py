"""NBA 72 帧片段的配对扰动。生成器只接收原生 XYV，不读标签、跟踪 ID 或球与篮网。"""
from dataclasses import dataclass
import math
import re
from types import SimpleNamespace

import numpy as np

from utils.experiment.inputs import direction_records, directions, manifests, selection
from utils.experiment.inputs.offset_inputs import AMPLITUDES
from utils.experiment.inputs.population import offset_plan, population
from utils.experiment.inputs.streams import research_stream
from utils.readers.anatomy import COCO

PROTOCOL = "atsr-nba-native72-20261226-v1"
DATA = "nba-native-72-v1"
SEEDS = (656422696, 1670989958, 1479325634)
# COCO17 顺序。两组基于训练集 P99.9 的权重由 perturb_verify 核对全精度原件。
NBA = (
    0.05896340995678744, 0.05996062287453016, 0.05973049681658953, 0.0637193484875604,
    0.06382162673553401, 0.06549643304610192, 0.06566263519905904, 0.06173770743307167,
    0.06212125086297272, 0.055524303868674726, 0.05586949295558567, 0.06265821166483418,
    0.06302897031373852, 0.0519317804086016, 0.051228617453783015, 0.049783937201155745,
    0.04876115472141962,
)
VOLLEYBALL = (
    0.05554925745380342, 0.06144428069379889, 0.062351207346105886, 0.050334429203038204,
    0.05418886747534293, 0.03151570116766807, 0.030268677020745947, 0.06257793900918263,
    0.06212447568302913, 0.14272758190681328, 0.12901031629067, 0.03639043192381816,
    0.04160526017458338, 0.024940482938442355, 0.023580092959981862, 0.06042398820995352,
    0.07096701054302233,
)
WEIGHTS = {"weighted": NBA, "uniform": None, "transfer": VOLLEYBALL, "long": NBA}
FACTORS = {**AMPLITUDES, "NBA-VB": 2.0, "NBA-S2": 2.0}
CONDITIONS = tuple(f"C{i}" for i in range(1, 14)) + ("NBA-VB", "NBA-S1", "NBA-S2")
MASKS = {"C1": "rand", "C5": "rand", "C7": "rand", "C2": "part", "C6": "part",
         "NBA-S1": "long", "NBA-S2": "long"}
SPECIAL = {"C13": "uniform", "NBA-VB": "transfer", "NBA-S2": "long"}


def _part(clip, key, seed, frames):
    """每段抽取 n 个槽位与部位组合。起点取 0..72−frames，保留零新增组合。"""
    key = dict(key, purpose=f"Part-{frames}f")
    slots = np.flatnonzero(clip.occupied).tolist()
    regions = []
    mask = np.zeros_like(clip.observed)
    if slots:
        indices = research_stream(seed, key).choice(len(slots) * 5, len(slots), replace=False)
        for i in indices:
            p, r = divmod(int(i), len(slots))
            m = slots[r]
            t = int(research_stream(seed, key, position=[m, p]).integers(73 - frames))
            area = (slice(t, t + frames), m, manifests.PART_JOINTS[p])
            mask[area] = clip.observed[area]
            regions.append((m, p, t))
    return mask, np.asarray(regions, dtype=np.int16).reshape(-1, 3)


@dataclass
class Offsets:
    points: np.ndarray  # 原槽位、关节、帧，保留抽取顺序
    angles: np.ndarray
    unit: np.ndarray
    conditional: np.ndarray
    pool: dict
    retries: list
    rejected_orders: list

    @property
    def index(self):
        m, j, t = self.points.T
        return t, m, j


def _angles(xy, scale, points, key):
    """与 P0 同一逐点随机流、双精度计算次序和七档回零保护。仅原点附近需精确有理数判定。"""
    m, j, t = points.T
    src = xy[t, m, j]
    length = scale[m, None]
    rows = points.tolist()
    angles = np.array([direction_records.random_angle(key, p, 1) for p in rows], dtype=float)
    unit = np.array([(math.cos(a), math.sin(a)) for a in angles], dtype=float).reshape(-1, 2)
    retries = []
    near = np.zeros(len(points), bool)
    for k in directions.MULTIPLIERS:
        target = src + (k * length) * unit
        if not np.isfinite(target).all() or (target == src).all(axis=1).any():
            raise ValueError("Nonfinite or ineffective NBA displacement")
        near |= (np.abs(target) < 1).all(axis=1)
    for i in np.flatnonzero(near):
        item = directions.propose(src[i], scale[m[i]], rows[i], key, direction_records.random_angle)
        if item["state"] != "accepted":
            raise ValueError(f"NBA direction failure: {item}")
        if item["retries"]:
            retries.append(dict(point=rows[i], attempts=item["attempts"]))
        angles[i], unit[i] = item["angle"], item["unit"]
    return angles, unit, retries


def _check_key(split, sample_id, draw, rounds):
    if (not isinstance(sample_id, str) or not re.fullmatch(r"[0-9]+-[0-9]+", sample_id)
            or split not in ("validation", "test", "train")
            or type(draw) is not int or draw not in rounds):
        raise ValueError("Invalid NBA split, sample ID or draw")


class Plan:
    """每个片段每轮创建一次。按需抽取各分组，清单留在准备端。"""
    def __init__(self, xy, v, *, split, sample_id, draw):
        _check_key(split, sample_id, draw, (1, 2, 3))
        video, anchor = sample_id.split("-")
        self.key = dict(protocol=PROTOCOL, data=DATA, split=split, video=video,
                        anchor=int(anchor), draw=draw)
        self.seed = SEEDS[draw - 1]
        self.xy, self.v = _native(xy, v)
        self.observed = np.any(self.xy != 0, axis=-1)
        self.occupied = self.observed.any((0, 2))
        pop = population(self.xy, self.observed, COCO)
        self.scale, self.eligible = pop["scale"], pop["E"]
        self.plan = offset_plan(pop["H"], self.eligible)
        clip = SimpleNamespace(observed=self.observed, occupied=self.occupied)
        _, rand = manifests.manifest(clip, dict(self.key, purpose="Rand"), self.seed)
        part, short = _part(clip, self.key, self.seed, 5)
        long, extended = _part(clip, self.key, self.seed, 18)
        self.masks = dict(rand=rand, part=part, long=long)
        self.regions = dict(part=short, long=extended)
        self._offsets = {}

    def offsets(self, arm):
        if arm not in self._offsets:
            weights = WEIGHTS[arm]
            if weights is not None:
                weights = np.asarray(weights)
            # 18 帧组独立筛选，绝不将它并入 C3–C13 的共同候选池。
            masks = [self.masks["rand"], self.masks["long" if arm == "long" else "part"]]
            item = selection.select(self.eligible, masks, self.plan,
                                    dict(self.key, purpose=arm + "-points"), self.seed, weights)
            if item["state"] not in ("selected", "skipped") or item["actual"] != self.plan["N"]:
                raise ValueError(f"NBA {self.key} {arm} {item['state']} shortage={item['shortage']}")
            points = np.asarray(item["points"], dtype=np.int16).reshape(-1, 3)
            key = dict(self.key, seed=self.seed, purpose=arm + "-directions")
            angles, unit, retries = _angles(self.xy, self.scale, points, key)
            cond = item["attempts"][-1]["conditional"] if len(points) else []
            self._offsets[arm] = Offsets(points, angles, unit, np.asarray(cond),
                                         item["pool"], retries, item["attempts"][:-1])
        return self._offsets[arm]

    def observable(self, condition):
        if condition not in CONDITIONS:
            raise ValueError("Expected an NBA perturbation condition")
        xy, v = self.xy.copy(), self.v.copy()
        if condition in FACTORS:
            group = self.offsets(SPECIAL.get(condition, "weighted"))
            t, m, j = group.index
            xy[t, m, j] += (FACTORS[condition] * self.scale[m, None]) * group.unit
        if condition in MASKS:
            missing = self.masks[MASKS[condition]]
            xy[missing] = 0
            v[missing] = 0
        return xy, v


def _native(xy, v):
    xy = np.array(xy, dtype=float, order="C", copy=True)
    v = np.array(v, dtype=float, order="C", copy=True)
    if (xy.shape != (72, 12, 17, 2) or v.shape != (72, 12, 17)
            or not np.isfinite(xy).all() or not ((v >= 0) & (v <= 1)).all()):
        raise ValueError("Expected finite NBA coordinates and visibility in [0,1]")
    return xy, v


def prepare(xy, v, *, split, sample_id, draw):
    return Plan(xy, v, split=split, sample_id=sample_id, draw=draw)


def observable(xy, v, *, split, sample_id, draw, condition):
    """只返回受扰坐标和可见度。C0 只运行一次，C14 由整窗入口独立构建。"""
    if condition == "C0":
        _check_key(split, sample_id, draw, (0,))
        return _native(xy, v)
    return prepare(xy, v, split=split, sample_id=sample_id, draw=draw).observable(condition)
