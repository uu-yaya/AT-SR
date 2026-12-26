"""正式 WS-41 局部预测。只给方法提供受扰 XY。C14 在独立入口按特征评价。"""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import shutil

import numpy as np
from utils.io import bits, need, now, read, save, sha
from utils.experiment.volleyball_weak import freeze
from utils.experiment.volleyball_weak.archive import EXPERIMENT, DATA
from utils.experiment.volleyball_weak.native import read_clip
from utils.experiment.volleyball_weak.roster import register
from utils.experiment.volleyball_weak.runner import perturb, repair

RUN = "ws41-local-v1"
WORK = EXPERIMENT / "workdir" / RUN
OUT = EXPERIMENT / "results" / RUN
SPEC = read(EXPERIMENT / "frozen/protocol.json")
DETECTORS = read(EXPERIMENT / "results/ws-components-20261227/calibration.json")[
    "detectors"
]
STAMP = "6801a2db6758a7016c95d84c6afe5dca20b2f92bb60832489480600fea9554ee"
VERSIONS = [
    (c, d)
    for d in range(4)
    for c in SPEC["conditions"]
    if (c == "C0") == (d == 0) and c != "C14"
]
PC = SPEC["controls"]["component_conditions"]
SHAPE = (41, 12, 17)
CENTER = (37, 12, 17)


def check(authorized):
    need(authorized is True, "Explicit WS-41 local test authorization required")
    info = freeze.check(installed=True)
    need(
        info["verification"] == STAMP
        and SPEC["status"] == "Frozen"
        and SPEC["rng"]["numpy"] == np.__version__
        and len(VERSIONS) == 49
        and {k: v["threshold"] for k, v in DETECTORS.items()}
        == SPEC["component_cutoffs"],
        "Changed local protocol",
    )
    groups, hashes = register(EXPERIMENT / "workdir/ws-verify-20261226/import")
    keys = groups["test"]
    need(
        len(keys) == len(set(keys)) == 1337
        and not set(keys).intersection(groups["train"] + groups["validation"]),
        "WS-41 roster",
    )
    return (
        keys,
        hashes,
        dict(
            run=RUN,
            verification=STAMP,
            split="test",
            official_local=True,
            training=False,
            labels=False,
            recognition=False,
            numpy=np.__version__,
            seeds=SPEC["seeds"],
            roster=freeze.partition(keys),
            implementation=sha(__file__),
        ),
    )


def source(key):
    native = read_clip(DATA, *key.split("-"), hashes=MEMBERS)
    x = np.ascontiguousarray(native.pose[..., :2], dtype=np.float64)
    x.flags.writeable = False
    return x, native.ball


def prepared(key, x):
    plans = [perturb.prepare(x, split="test", sample_id=key, draw=d) for d in range(4)]
    for c, d in VERSIONS:
        yield c, d, plans[d], plans[d].observable(c)


def predict(c, y):
    """返回可判域、各检测结果和每个坐标方法实际写入位置及坐标。"""
    z = repair.trace(y)
    alarms = {
        "PAD-" + a: z["peak"] & (z["score"] > t) for a, t in repair.THRESHOLDS.items()
    }
    if c in PC:
        can, extra = repair.detection_ablation(y, DETECTORS)
        need(
            np.array_equal(can, z["can"])
            and np.array_equal(extra.pop("PAD"), alarms["PAD-W"]),
            "PAD parity",
        )
        alarms.update({"w/o " + k: v for k, v in extra.items()})
    flags = {"can": z["can"], **alarms}
    updates = {}
    for name in SPEC["recognition"].get(c, ()):
        if name in repair.RAW:
            continue
        result = repair.repair(y, name)
        expected = (
            alarms["PAD-" + repair.ARMS.get(name, "W")]
            if name != "Miss-Only"
            else np.zeros_like(z["can"])
        )
        need(
            np.array_equal(result["alarm"][2:-2], expected)
            and not result["alarm"][[0, 1, -2, -1]].any(),
            "Wrong detector",
        )
        valid = result["post_valid"]
        update = result["accepted"] | (valid & ~z["observed"])
        final = result["coordinates"]
        need(
            np.isfinite(final).all()
            and np.array_equal(z["observed"] | update, valid)
            and np.array_equal(final[~update], y[~update])
            and not (result["accepted"] & ~result["alarm"]).any(),
            "Could not reconstruct output",
        )
        updates[name] = (update, final[update])
    if "w/o OFMR" in updates:
        full, ab = updates["AT-SR-W"], updates["w/o OFMR"]
        need(
            np.array_equal(full[0], ab[0])
            and np.array_equal(
                full[1][z["observed"][full[0]]], ab[1][z["observed"][ab[0]]]
            ),
            "OFMR changed SOR",
        )
    return flags, updates, int(z["reject"])


def pack(key):
    x, ball = source(key)
    header = dict(id=IDENTITY, key=key, source=bits(x), ball=bits(ball), rows=[])
    masks, writes, coords = [], [], []
    for c, d, _, y in prepared(key, x):
        before = bits(y)
        flags, updates, rejected = predict(c, y)
        need(bits(y) == before, "Modified input")
        header["rows"].append([c, d, before, list(flags), list(updates), rejected])
        masks.extend(np.packbits(flag) for flag in flags.values())
        for update, values in updates.values():
            writes.append(np.packbits(update))
            coords.append(values)
    need(
        len(masks) == 235
        and len(writes)
        == (
            212
            - sum(
                m in repair.RAW
                for c, d in VERSIONS
                for m in SPEC["recognition"].get(c, ())
            )
        ),
        "Incomplete predictions",
    )
    data = io.BytesIO()
    np.savez(
        data,
        header=json.dumps(header, sort_keys=True),
        flags=np.stack(masks),
        writes=np.stack(writes),
        coordinates=np.concatenate(coords),
    )
    return data.getvalue()


def path(key):
    return WORK / "predictions" / (key + ".bin")


def load(key, expected=None):
    raw = path(key).read_bytes()
    if expected is not None:
        need(hashlib.sha256(raw).hexdigest() == expected, "Prediction file changed")
    need(raw[:32] == hashlib.sha256(raw[32:]).digest(), "Bad payload")
    with np.load(io.BytesIO(raw[32:]), allow_pickle=False) as f:
        h = json.loads(str(f["header"]))
        need(
            h["id"] == IDENTITY and h["key"] == key and len(h["rows"]) == len(VERSIONS),
            "Stale predictions",
        )
        return h, f["flags"], f["writes"], f["coordinates"]


def one(key):
    target = path(key)
    if target.exists():
        load(key)
    else:
        body = pack(key)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(hashlib.sha256(body).digest() + body)
        tmp.replace(target)
    return key, sha(target)


def initialize(authorized):
    global KEYS, MEMBERS, IDENTITY
    KEYS, MEMBERS, IDENTITY = check(authorized)


def run(authorized, workers):
    initialize(authorized)
    need(not (WORK / "seal.json").exists() and not OUT.exists(), "Completed run exists")
    need(shutil.disk_usage(EXPERIMENT).free > 10 * 1024**3, "Insufficient space")
    (WORK / "predictions").mkdir(parents=True, exist_ok=True)
    print(now(), "Start", len(KEYS), workers, IDENTITY, flush=True)
    records = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for key, digest in pool.imap_unordered(one, KEYS, chunksize=1):
            records[key] = digest
            if len(records) % 50 == 0 or len(records) in (1, 2, len(KEYS)):
                print(now(), len(records), "/", len(KEYS), flush=True)
    need(
        set(records) == set(KEYS) and check(authorized)[2] == IDENTITY,
        "Incomplete or changed run",
    )
    for key in KEYS[:2]:
        need(
            path(key).read_bytes()[32:] == pack(key),
            "Serial and worker predictions differ",
        )
    need(all(sha(path(k)) == v for k, v in records.items()), "Seal mismatch")
    save(
        WORK / "seal.json",
        dict(identity=IDENTITY, versions=VERSIONS, files=records, at=now()),
    )
    print(now(), "Sealed", sha(WORK / "seal.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--authorize-local-test", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    a = p.parse_args()
    run(a.authorize_local_test, a.workers)
