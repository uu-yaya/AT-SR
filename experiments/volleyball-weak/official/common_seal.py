"""按冻结共同窗口协议封存测试集局部修复结果。只取骨架与球坐标。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
from utils.experiment.inputs import manifests, paired_checks, selection
from utils.experiment.inputs.population import offset_plan, population
from utils.experiment.nba.perturb import _angles
from utils.experiment.volleyball_weak.archive import ROOT, EXPERIMENT
from utils.experiment.volleyball_weak.roster import register, reference
from utils.io import bits, need, now, observed, read, save, sha, verify_files
from utils.readers.anatomy import COCO

sys.path.insert(0, str(EXPERIMENT / "common20"))
import check as common  # noqa: E402
import paired  # noqa: E402

NAME = "ws-common20-local-v1"
WORK = EXPERIMENT / "workdir" / NAME
OUT = EXPERIMENT / "results" / NAME
FROZEN = EXPERIMENT / "frozen"
PIN = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
SOURCES = ("FS-20", "WS-20")
VERSIONS = [("C0", 0)] + [(f"C{k}", d) for d in range(1, 4) for k in range(1, 8)]
FIELDS = ("post_valid", "alarm", "accepted", "M_remain")
SHAPE = (20, 12, 17)


def protocol():
    cert = read(FROZEN / "verification.json")
    need(
        sha(FROZEN / "verification.json")
        == PIN
        == (FROZEN / "verification.sha256").read_text().strip()
        and cert["status"] == "verified"
        and cert["protocol_frozen"]
        and cert["protocol_sha256"] == sha(FROZEN / "protocol.json")
        and cert["split_sha256"] == sha(FROZEN / "split.json"),
        "Frozen receipt mismatch",
    )
    verify_files(ROOT, cert["sources"])
    spec = read(FROZEN / "protocol.json")
    cfg = spec["common20"]
    need(
        cfg["window"] == [10, 30]
        and cfg["assignment_before_slice"]
        and cfg["position_uniform"]
        and not cfg["recognition"]
        and cfg["conditions"] == [f"C{k}" for k in range(8)]
        and cfg["thresholds"]["R"] == common.calibrate.load()["threshold"]
        and spec["rng"]["split"] == "actual_partition"
        and spec["rng"]["numpy"] == np.__version__
        and len(spec["seeds"]) == 3,
        "Incorrect common protocol",
    )
    return dict(cfg, seeds=spec["seeds"])


def roster():
    groups, members = register(common.calibrate.INPUT / "import")
    split = read(FROZEN / "split.json")["parts"]["test"]
    ids = groups["test"]
    need(
        len(ids) == len(set(ids)) == split["clips"] == 1337
        and sorted({int(x.split("-")[0]) for x in ids}) == split["videos"]
        and sha256("\n".join(ids).encode()).hexdigest() == split["ordered_keys_sha256"]
        and not set(ids).intersection(groups["validation"] + groups["train"]),
        "Wrong split",
    )
    return ids, members


def inputs(xy, sid, source, cfg):
    """按实际 test 分区单独派生。同一来源同一轮的所有方法都用同一版本。"""
    obs = observed(xy)
    need(
        xy.shape == SHAPE + (2,) and xy.dtype == np.float64 and np.isfinite(xy).all(),
        "Bad XY",
    )
    clip = SimpleNamespace(xy=xy, observed=obs, occupied=obs.any((0, 2)), name=sid)
    pop = population(xy, obs, COCO)
    plan = offset_plan(pop["H"], pop["E"])
    empty = np.zeros_like(obs)
    yield xy.copy(), empty, empty
    v, a = sid.split("-")
    for draw, seed in enumerate(cfg["seeds"], 1):
        key = dict(
            protocol=cfg["rng_protocol"],
            data=cfg["source_domains"][source],
            split="test",
            video=v,
            anchor=int(a),
            draw=draw,
        )
        masks = [
            manifests.manifest(clip, dict(key, purpose=k), seed)[1]
            for k in ("Rand", "Part-5f")
        ]
        sel = selection.select(
            pop["E"], masks, plan, dict(key, purpose="uniform-points"), seed, None
        )
        need(
            sel["actual"] == plan["N"]
            and sel["state"] in ("selected", "skipped")
            and not sel["retries"],
            f"Selection shortage {sid}",
        )
        paired_checks.check_selection(clip, pop, sel, masks)
        pts = np.asarray(sel["points"], dtype=np.int16).reshape(-1, 3)
        _, unit, _ = _angles(
            xy, pop["scale"], pts, dict(key, purpose="uniform-directions", seed=seed)
        )
        m, j, t = pts.T
        target = empty.copy()
        target[t, m, j] = True
        rand, part = masks
        for miss, k in (
            (rand, 0),
            (part, 0),
            (empty, 1),
            (empty, 2),
            (rand, 2),
            (part, 2),
            (rand, 1),
        ):
            raw = xy.copy()
            raw[miss] = 0
            off = target if k else empty
            if k:
                raw[t, m, j] += (k * pop["scale"][m, None]) * unit
            need(
                np.array_equal(observed(raw), obs & ~miss)
                and np.array_equal((obs & ~miss).any((0, 2)), clip.occupied)
                and np.array_equal((raw != xy).any(-1), miss | off)
                and not (miss & off).any(),
                f"Changed plan or slot occupancy {sid} {source} draw {draw}",
            )
            yield raw, miss, off


def methods(source):
    return ["Miss-Only", "Naive-Rep-V", "AT-SR-V"] + (
        ["Naive-Rep-R", "AT-SR-R"] if source == "WS-20" else []
    )


def pack(payload, source, xy, sid, cfg):
    """按版本保存稀疏坐标与布尔状态，评分端无须重新调用检测或修复。"""
    cuts = {k: cfg["thresholds"][k] for k in cfg["thresholds_by_source"][source]}
    masks, raw_off, flags, positions, values, hashes, rejected = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for _, (raw, miss, off) in zip(VERSIONS, inputs(xy, sid, source, cfg), strict=True):
        predictions = paired.predict(raw, cuts)
        need(list(predictions) == methods(source), "Different method order")
        masks.append(np.packbits([miss, off], axis=None))
        raw_off.append(raw[off])
        hashes.append(bits(raw))
        for state in predictions.values():
            q = state["coordinates"]
            flag = np.packbits([state[k] for k in FIELDS], axis=None)
            delta = np.flatnonzero((q.view("u8") != xy.view("u8")).any(-1)).astype(
                np.uint16
            )
            positions.append(delta)
            values.append(q.reshape(-1, 2)[delta])
            flags.append(flag)
            rejected.append(state["reject"])
            hashes.append(bits(q))
    payload.update(
        {
            source + "_" + k: v
            for k, v in dict(
                xy=xy,
                masks=np.stack(masks),
                off=np.concatenate(raw_off),
                flags=np.stack(flags),
                ptr=np.cumsum([0] + list(map(len, positions))),
                pos=np.concatenate(positions),
                values=np.concatenate(values),
                reject=np.array(rejected, dtype=np.uint8),
                hashes=np.asarray(hashes, dtype="S64"),
            ).items()
        }
    )


def initialize(cfg):
    global CONFIG, IDS, MEMBERS, FS
    CONFIG = cfg
    IDS, MEMBERS = roster()
    FS = reference()


def one(index):
    sid = IDS[index]
    dst = WORK / (sid + ".npz")
    stamp = dst.with_suffix(".json")
    if stamp.exists():
        entry = read(stamp)
        need(
            entry["sample_id"] == sid and sha(dst) == entry["sha256"],
            "Changed checkpoint",
        )
        return entry
    full, short = common.aligned(sid, FS, MEMBERS)
    obj = dict(identity=paired.identity(short.ids, short.ambiguous))
    for source, xy in zip(SOURCES, (full, short.pose[..., :2]), strict=True):
        pack(obj, source, np.ascontiguousarray(xy), sid, CONFIG)
    tmp = dst.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **obj)
    tmp.replace(dst)
    entry = dict(sample_id=sid, sha256=sha(dst), ball_sha256=bits(short.ball))
    save(stamp, entry)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-test-only", action="store_true", required=True)
    parser.parse_args()
    cfg = protocol()
    ids, _ = roster()
    need(
        WORK.resolve() == WORK and not (WORK / "seal.json").exists(),
        "Unsafe or sealed batch",
    )
    WORK.mkdir(exist_ok=True)
    run = dict(
        freeze=PIN,
        batch=NAME,
        code=sha(__file__),
        split="test",
        labels=False,
        recognition=False,
        training=False,
        common20=cfg,
    )
    if (WORK / "run.json").exists():
        need(run == read(WORK / "run.json"), "Different run")
    else:
        save(WORK / "run.json", run)
    entries = []
    print(now(), "test pairs", len(ids), flush=True)
    with ProcessPoolExecutor(
        max_workers=2, initializer=initialize, initargs=(cfg,)
    ) as pool:
        for i, item in enumerate(pool.map(one, range(len(ids))), 1):
            entries.append(item)
            if i % 50 == 0:
                print(now(), i, flush=True)
    need(
        [x["sample_id"] for x in entries] == ids
        and protocol() == cfg
        and sha(__file__) == run["code"],
        "Changed sources or samples",
    )
    with (WORK / "index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=entries[0], lineterminator="\n")
        w.writeheader()
        w.writerows(entries)
    save(
        WORK / "seal.json",
        dict(**run, clips=len(ids), time=now(), index_sha256=sha(WORK / "index.csv")),
    )
    print(now(), "Sealed", len(ids), sha(WORK / "seal.json"), flush=True)


if __name__ == "__main__":
    main()
