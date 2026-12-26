"""WS-41 验证集 C14。抽中整窗部位后保留非空槽位，评分清单与受扰坐标分开。"""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import yaml

from utils.experiment.inputs.build import fingerprint
from utils.experiment.inputs.manifests import PART_JOINTS, PART_NAMES
from utils.experiment.inputs.streams import domain_words
from utils.experiment.inputs.whole_window import Exhausted, LIMIT
from utils.io import need, observed, sha


@lru_cache(maxsize=1)
def _protocol():
    config = Path(__file__).resolve().parents[1] / "validation/protocol.yaml"
    need(
        sha(config)
        == "04dee10be614fc848e828666ffa1a141cdcb1302318bb4cf18d61a455d156a4a",
        "Unexpected WS-3 protocol",
    )
    cfg = yaml.safe_load(config.read_bytes())
    need(
        cfg["split"] == "validation"
        and cfg["rng"] == "PCG64/sha256-le32-v1"
        and cfg["numpy"] == np.__version__
        and not cfg["training"]
        and not cfg["test"]
        and not cfg["use_labels"],
        "Unexpected C14 scope",
    )
    return cfg["schema"], cfg["domain"], tuple(cfg["seeds"])


def _key(sample_id, draw):
    need(
        isinstance(sample_id, str)
        and re.fullmatch(r"(?:0|[1-9][0-9]*)-(?:0|[1-9][0-9]*)", sample_id)
        and type(draw) is int
        and draw in (1, 2, 3),
        "Invalid C14 sample or draw",
    )
    protocol, data, seeds = _protocol()
    video, anchor = sample_id.split("-")
    return dict(
        protocol=protocol,
        data=data,
        split="validation",
        video=video,
        anchor=int(anchor),
        draw=draw,
        purpose="Part-41f",
        seed=seeds[draw - 1],
    )


def _choice(key, count, attempt):
    # Part-41f 只在 WS-41 登记。按 research_stream 同序派生，保留其余实验的用途白名单。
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
    seed = np.random.SeedSequence([key["seed"], *domain_words(domain)])
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.choice(len(PART_NAMES) * count, count, replace=False)


def _observations(xy):
    need(
        xy.shape == (41, 12, 17, 2)
        and xy.dtype.kind in "iuf"
        and np.isfinite(xy).all(),
        "Expected finite WS-41 coordinates",
    )
    return observed(xy)


def _identity(record, mask):
    # 与 whole_window 一致。为节省清单空间，指纹包含的逐点索引由复核时重建。
    return fingerprint(
        dict(record, added=np.argwhere(mask.transpose(1, 2, 0)).tolist())
    )


def prepare(xy, sample_id, draw):
    """生成一版验证输入，调用者按 WS-3 验证名册核对样本身份。"""
    key = _key(sample_id, draw)
    xy = np.asarray(xy)
    obs = _observations(xy)
    occupied = obs.any(axis=(0, 2))
    slots = np.flatnonzero(occupied).tolist()
    mask = np.zeros_like(obs)
    attempts = []
    regions = []
    if slots:
        for n in range(1, LIMIT + 1):
            mask.fill(False)
            regions = []
            for i in _choice(key, len(slots), n):
                part, k = divmod(int(i), len(slots))
                m = slots[k]
                area = (slice(None), m, PART_JOINTS[part])
                mask[area] = obs[area]
                regions.append(
                    dict(
                        slot=m,
                        part=PART_NAMES[part],
                        start=0,
                        length=len(mask),
                        added=int(mask[area].sum()),
                    )
                )
            lost = np.flatnonzero(occupied & ~(obs & ~mask).any((0, 2))).tolist()
            attempts.append(dict(attempt=n, lost=lost, regions=regions))
            if not lost:
                break
        else:
            raise Exhausted(attempts)
    record = dict(
        **key,
        slots=slots,
        observations=int(obs.sum()),
        regions=regions,
        skipped=not slots,
        attempt_count=len(attempts),
        attempts=attempts,
        retries=max(0, len(attempts) - 1),
    )
    record["miss_id"] = _identity(record, mask)
    target = xy.copy()
    target[mask] = 0
    return target, mask, record


def verify_mask(xy, mask, manifest):
    """独立复播每组抽样并核对拒绝原因、最终点集、非空槽位与无端点条件。"""
    obs = _observations(np.asarray(xy))
    mask = np.asarray(mask)
    need(mask.shape == obs.shape and mask.dtype == np.bool_, "Invalid C14 mask")
    need(isinstance(manifest, dict), "Invalid C14 record")
    key = _key(
        f"{manifest.get('video')}-{manifest.get('anchor')}", manifest.get("draw")
    )
    slots = np.flatnonzero(obs.any((0, 2))).tolist()
    attempts = manifest.get("attempts")
    need(
        isinstance(attempts, list)
        and len(attempts) <= LIMIT
        and bool(attempts) == bool(slots),
        "Invalid C14 attempts",
    )
    pool = [(m, part) for part in PART_NAMES for m in slots]
    joints = dict(zip(PART_NAMES, PART_JOINTS, strict=True))
    expected = np.zeros_like(obs)
    for n, entry in enumerate(attempts, 1):
        expected.fill(False)
        regions = []
        for i in _choice(key, len(slots), n):
            m, part = pool[i]
            axis = joints[part]
            expected[:, m, axis] = obs[:, m, axis]
            regions.append(
                dict(
                    slot=m,
                    part=part,
                    start=0,
                    length=41,
                    added=int(obs[:, m, axis].sum()),
                )
            )
        lost = [m for m in slots if not (obs[:, m] & ~expected[:, m]).any()]
        need(
            entry == dict(attempt=n, regions=regions, lost=lost)
            and bool(lost) == (n < len(attempts)),
            "Invalid C14 redraw",
        )
    need(
        np.array_equal(mask, expected)
        and not (mask & ~obs).any()
        and not (mask.any(0) & (obs & ~mask).any(0)).any(),
        "Invalid C14 no-endpoint mask",
    )
    rebuilt = dict(
        **key,
        slots=slots,
        observations=int(obs.sum()),
        regions=attempts[-1]["regions"] if attempts else [],
        skipped=not slots,
        attempt_count=len(attempts),
        attempts=attempts,
        retries=max(0, len(attempts) - 1),
    )
    rebuilt["miss_id"] = _identity(rebuilt, expected)
    need(fingerprint(manifest) == fingerprint(rebuilt), "C14 manifest mismatch")
