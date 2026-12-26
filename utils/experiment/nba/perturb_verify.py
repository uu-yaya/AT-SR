"""Rebuild the three NBA validation draws from checked XYV, with private replay records."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from utils.io import bits, need, now, read, save, sha
from utils.readers.anatomy import COCO
from utils.experiment.inputs import direction_records, directions, manifests, offset, selection, streams
from . import perturb as p

WORK = Path("experiments/nba/workdir")
PAD = WORK / "nba-pad-validation-20261226"
NATIVE = WORK / "nba-ofmr-rmfm-20261226/native"
OLD = WORK / "nba-scg-20261226/validation/inputs"
TRAIN = WORK / "nba-p999-pad-20261226/freeze/weights.json"
ARMS = WORK / "nba-sampling-20261226/output/arms.json"
SPLIT = WORK / "nba-0.2-0.3-20261226/split/validation_clips.csv"
PINS = {
    TRAIN: "e76a88eb5d24c6e87ff450aa97e6a6fe99e7e68f42e6c84c4baff85fdfaea344",
    ARMS: "c0fd39986d58bb7813eb9182e304a59e51598a372fc99a909eafa8a6f52c987e",
    NATIVE / "receipt.json": "e2afc32a45a5863d965f89c672959ab1831ba015603decab90198c43086e96d9",
    OLD / "receipt.json": "21ce2ddf3c613b91e7deb1518b0448fb4cd95b4541077af7b21670c582bd2fba",
    PAD / "inputs/receipt.json": "9146bc187a248275852c8c86c4d091b9b6f8bed4cd485d93937a63d437fdb89f",
}
NEW = ("C8", "C9", "C10", "C11", "C12", "C13", "NBA-VB", "NBA-S1", "NBA-S2")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dependencies():
    refs = dict(PINS)
    for path, expected in PINS.items():
        need(sha(path) == expected, f"Upstream receipt changed: {path}")
    native = read(NATIVE / "receipt.json")
    receipt = read(PAD / "inputs/receipt.json")
    old = read(OLD / "receipt.json")
    refs[PAD / "protocol.json"] = receipt["protocol"]
    refs[PAD / "inputs/roster.csv"] = receipt["files"]["roster.csv"]
    refs[NATIVE / "index.csv"] = native["index_sha256"]
    refs[OLD / "replay.csv"] = old["replay_sha256"]
    refs[SPLIT] = native["source_sha256"][str(SPLIT)]
    for path, expected in refs.items():
        need(sha(path) == expected, f"Source changed: {path}")
    cfg, w, arms = read(PAD / "protocol.json"), read(TRAIN), read(ARMS)
    need(cfg["version"] == p.PROTOCOL and cfg["data"] == p.DATA and cfg["numpy"] == np.__version__
         and cfg["seeds"] == old["seeds"] == list(p.SEEDS) and cfg["split"] == "validation"
         and cfg["joints"] == w["joints"] == arms["joints"] == list(COCO)
         and cfg["weights_id"] == old["weights_id"] == w["weights_id"]
         and cfg["weights"] == w["weights"] == list(p.NBA)
         and arms["normalized_reference_only"]["volleyball_transfer"] == list(p.VOLLEYBALL),
         "NBA selection protocol mismatch")
    roster, native, previous = (rows(f) for f in (
        PAD / "inputs/roster.csv", NATIVE / "index.csv", OLD / "replay.csv"))
    need(len(roster) == len(native) == len(previous) == 1528
         and {r["video_id"] for r in roster} == set(cfg["games"])
         and len(set(cfg["games"])) == 30 and len({r["sample_id"] for r in roster}) == 1528,
         "Validation scope mismatch")
    return list(zip(roster, native, previous, strict=True)), {str(k): v for k, v in refs.items()}


def source(record):
    r, n, a = record
    i = int(r["index"])
    need(i == int(n["index"]) == int(a["index"]) and r["sample_id"] == n["sample_id"]
         and r["sample_id"] == r["video_id"] + "-" + r["clip_id"], "Sample order changed")
    original = PAD / f"inputs/public/{i:04d}.npy"
    private = PAD / f"inputs/private/{i:04d}.npz"
    features = NATIVE / f"{i:04d}.npz"
    need(sha(original) == a["original"] == n["public_sha256"] and sha(features) == n["sha256"]
         and sha(private) == a["private"], f"Damaged validation archive {i}")
    xy = np.load(original, allow_pickle=False)[0]
    with np.load(features, allow_pickle=False) as f:
        v, objects = f["visible"], f["objects"]
    need(bits(xy) == n["xy_sha256"] == a["C0_0"] and bits(v) == n["visible_sha256"]
         and bits(objects) == n["objects_sha256"], f"Invalid original inputs {i}")
    return xy, v, private


def check_regions(plan, label, duration):
    slots = np.flatnonzero(plan.occupied)
    regions = plan.regions[label]
    need(len(regions) == len(slots) == len(np.unique(regions[:, :2], axis=0)), label)
    mask = np.zeros_like(plan.observed)
    for m, part, start in regions:
        need(m in slots and 0 <= part < 5 and 0 <= start <= 72 - duration, "Invalid region")
        mask[start:start + duration, m, manifests.PART_JOINTS[part]] = True
    need(np.array_equal(mask & plan.observed, plan.masks[label]), f"Inconsistent {label} mask")


def check_arm(plan, arm):
    off = plan.offsets(arm)
    t, m, j = off.index
    mask = plan.masks["long" if arm == "long" else "part"]
    pool = plan.eligible & ~(mask | plan.masks["rand"])
    count = plan.plan["N"]
    picked = np.zeros_like(pool)
    picked[t, m, j] = True
    need(pool[t, m, j].all() and not (picked[:-1] & picked[1:]).any()
         and len(t) == count == picked.sum()
         and off.pool["size"] == pool.sum()
         and off.pool["members"]["sha256"] == bits(pool.transpose(1, 2, 0)),
         f"Invalid selected positions {arm}")
    need(np.isfinite(off.conditional).all() and ((off.conditional > 0) & (off.conditional <= 1)).all()
         and off.conditional.shape == (count,)
         and np.allclose(np.linalg.norm(off.unit, axis=-1), 1., atol=4e-16, rtol=0), arm)
    return picked


def check_observable(plan, condition, masks, disp):
    xy, v = plan.observable(condition)
    miss = masks.get(condition, np.zeros_like(plan.observed))
    expected = np.zeros_like(plan.observed)
    if condition in disp:
        arm, factor = disp[condition]
        off = plan.offsets(arm)
        t, m, j = off.index
        expected[t, m, j] = True
        delta = xy[t, m, j] - plan.xy[t, m, j]
        bound = np.spacing(np.abs(xy[t, m, j])) + np.spacing(np.abs(plan.xy[t, m, j]))
        target = off.unit * (plan.scale[m, None] * factor)
        need((np.abs(delta - target) <= bound + np.spacing(np.abs(target))).all()
             and np.allclose(np.linalg.norm(delta, axis=1), plan.scale[m] * factor,
                             atol=1e-10, rtol=1e-14), f"Wrong displacement in {condition}")
        for point in xy[t, m, j][(np.abs(xy[t, m, j]) < 1).all(axis=1)]:
            need(not directions.protected(point), "Invalid landing")
    need(not (miss & expected).any() and not (miss & ~plan.observed).any()
         and np.array_equal((xy != plan.xy).any(-1), miss | expected)
         and np.array_equal((xy != 0).any(-1), plan.observed & ~miss)
         and np.array_equal(v, np.where(miss, 0, plan.v)), f"XYV mismatch in {condition}")
    return bits(xy), bits(v)


def build(job):
    out, record = job
    r, native, previous = record
    i, name = int(r["index"]), r["sample_id"]
    xy, v, private = source(record)
    packed = dict(sample_id=name, split="validation")
    index, versions = [], []

    def version(d, c, x_hash, v_hash):
        if c not in NEW:
            need(previous[f"{c}_{d}"] == x_hash, f"Changed {name}/{c}/{d}")
        versions.append(dict(index=i, sample_id=name, draw=d, condition=c, xy=x_hash,
                             visible=v_hash, objects=native["objects_sha256"]))

    x0, v0 = p.observable(xy, v, split="validation", sample_id=name, draw=0, condition="C0")
    version(0, "C0", bits(x0), bits(v0))
    with np.load(private, allow_pickle=False) as old:
        for d in (1, 2, 3):
            plan = p.prepare(xy, v, split="validation", sample_id=name, draw=d)
            check_regions(plan, "part", 5)
            check_regions(plan, "long", 18)
            need(np.array_equal(plan.scale, old["scale"]) and np.array_equal(plan.observed, old["observed"])
                 and np.array_equal(plan.regions["part"], old[f"zones{d}"]), "Original metadata mismatch")
            packed["scale"] = plan.scale
            for label, mask in plan.masks.items():
                packed[f"{label}_{d}"] = np.packbits(mask)
                if label != "long":
                    need(np.array_equal(np.packbits(mask), old[f"{label}{d}"]), "Changed base mask")
            for label, areas in plan.regions.items():
                packed[f"{label}_regions_{d}"] = areas
            rec = dict(index=i, sample_id=name, draw=d, seed=plan.seed,
                       observed=int(plan.observed.sum()), E=plan.plan["e"], planned=plan.plan["N"],
                       **{k: int(v.sum()) for k, v in plan.masks.items()})
            picked = {}
            for arm in p.WEIGHTS:
                picked[arm] = check_arm(plan, arm)
                off = plan.offsets(arm)
                if arm != "long":
                    need(off.pool == plan.offsets("weighted").pool, "Unpaired pool")
                for field in ("points", "unit", "angles", "conditional"):
                    value = getattr(off, field)
                    packed[f"{arm}_{field}_{d}"] = value
                    if arm == "weighted":
                        need(np.array_equal(value, old[f"{field}{d}"]), "Changed base drawing")
                packed[f"{arm}_log_{d}"] = json.dumps([off.rejected_orders, off.retries])
                rec[arm + "_pool"] = off.pool["size"]
                rec[arm + "_pool_sha256"] = off.pool["members"]["sha256"]
                rec[arm + "_actual"] = len(off.points)
                rec[arm + "_direction_retries"] = sum(len(r["attempts"]) - 1 for r in off.retries)
                rec[arm + "_selection_retries"] = len(off.rejected_orders)
                rec[arm + "_by_joint"] = json.dumps(np.bincount(off.points[:, 1], minlength=17).tolist())
            for arm in ("uniform", "transfer", "long"):
                rec[arm + "_overlap_C4"] = int((picked[arm] & picked["weighted"]).sum())
            index.append(rec)
            m = plan.masks
            masks = dict(C1=m["rand"], C2=m["part"], C5=m["rand"], C6=m["part"], C7=m["rand"])
            masks["NBA-S1"] = masks["NBA-S2"] = m["long"]
            disp = {f"C{k}": ("weighted", f) for k, f in
                    enumerate([1, 2, 2, 2, 1, .5, .75, 1.25, 1.5, 1.75], 3)}
            disp.update({"NBA-S2": ("long", 2), "C13": ("uniform", 2), "NBA-VB": ("transfer", 2)})
            for c in p.CONDITIONS:
                version(d, c, *check_observable(plan, c, masks, disp))
    path = out / f"private/{i:04d}.npz"
    with path.open("xb") as f:
        np.savez(f, **packed)
    with np.load(path, allow_pickle=False) as saved:
        need(set(saved) == set(packed) and all(np.array_equal(saved[k], v) for k, v in packed.items()),
             "Private archive failed readback")
    return index, versions, dict(index=i, sample_id=name, sha256=sha(path))


def summary(index):
    totals = {k: sum(r[k] for r in index) for k in ("observed", "E", "planned", "rand", "part", "long")}
    totals["added_rates"] = {k: totals[k] / totals["observed"] for k in ("rand", "part", "long")}
    totals["long_missing"] = totals.pop("long")
    for arm in p.WEIGHTS:
        by_joint = np.sum([json.loads(r[arm + "_by_joint"]) for r in index], axis=0)
        actual = sum(r[arm + "_actual"] for r in index)
        need(by_joint.sum() == actual == totals["planned"], "Totals mismatch")
        totals[arm] = dict(actual=actual, counts=by_joint.tolist(),
                           proportions=(by_joint / actual).tolist() if actual else None,
                           selection_retries=sum(r[arm + "_selection_retries"] for r in index),
                           direction_retries=sum(r[arm + "_direction_retries"] for r in index))
    return totals


def table(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verify(out, jobs):
    records, refs = dependencies()
    need(1 <= jobs <= 4 and out.resolve().is_relative_to(WORK.resolve()), "Invalid Verify run settings")
    code = {str(path.relative_to(Path.cwd())): sha(path) for path in (
        Path(m.__file__).resolve() for m in (p, streams, manifests, offset, selection, directions, direction_records)
    )}
    for path in [Path(__file__).resolve().relative_to(Path.cwd()), Path("utils/experiment/inputs/population.py"),
                 Path("utils/experiment/inputs/offset_inputs.py"), Path("utils/readers/anatomy.py")]:
        code[str(path)] = sha(path)
    out.mkdir(parents=True, exist_ok=False)
    (out / "private").mkdir()
    meta = dict(time=now(), owner="NBA Verify", protocol=p.PROTOCOL, data=p.DATA, split="validation",
                seeds=p.SEEDS, base="C0–C7", additional=NEW, short_screen=["Rand", "Part-5f"],
                long_screen=["Rand", "Part-18f"], weights=p.WEIGHTS, joints=COCO, jobs=jobs,
                official_test=False, activity_labels=False, model_training=False,
                python=platform.python_version(), numpy=np.__version__,
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code=code, sources=refs)
    save(out / "protocol.json", meta)
    start = time.monotonic()
    index, versions, truth = [], [], []
    with ProcessPoolExecutor(jobs) as pool:
        for i, (cells, items, hashes) in enumerate(pool.map(build, [(out, r) for r in records])):
            need(i == hashes["index"] and len(cells) == 3 and len(items) == 49, "Coverage mismatch")
            index.extend(cells)
            versions.extend(items)
            truth.append(hashes)
            if not i or (i + 1) % 100 == 0:
                print(now(), i + 1, "clips", round(time.monotonic() - start, 1), "s", flush=True)
    need(len({(r["sample_id"], r["condition"], r["draw"]) for r in versions}) == 1528 * 49,
         "Duplicate validation output")
    need(all(sha(k) == v for k, v in {**code, **refs}.items()), "Code or dependencies changed")
    table(out / "pairs.csv", index)
    table(out / "observable.csv", versions)
    table(out / "private.csv", truth)
    files = {f: sha(out / f) for f in ("protocol.json", "pairs.csv", "observable.csv", "private.csv")}
    receipt = dict(status="verified", split="validation", games=30, clips=len(truth), draws=len(index),
                   unchanged_xy=len(versions) - len(NEW) * len(index), added=len(NEW) * len(index),
                   total=len(versions), files=files, totals=summary(index),
                   rounds=[summary([r for r in index if r["draw"] == d]) for d in (1, 2, 3)],
                   time=now(), seconds=time.monotonic() - start)
    save(out / "receipt.json", receipt)
    print(now(), "verified", len(versions), receipt["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    verify(args.output, args.jobs)
